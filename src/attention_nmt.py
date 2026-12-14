"""Seq2Seq Encoder-Decoder, Scaled Dot-Product/Multi-Head Attention, Positional Encoding, Transformer и обучение NMT."""

import copy
import io
import math
import random
from collections.abc import Callable, Sequence
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset

from src.diagnostics_and_metrics import get_multihead_attention_alignment_matrices
from src.vocab_and_dataset import (
    EOS_TOKEN,
    PAD_TOKEN,
    SOS_TOKEN,
    UNK_TOKEN,
    decode_token_indices,
)

DEFAULT_NUM_HEADS = 3
ATTENTION_MASK_VALUE = -1e9
DEFAULT_MAXIMUM_SEQUENCE_LENGTH = 50
DEFAULT_MAXIMUM_TRANSLATION_LENGTH = 50
DEFAULT_IGNORE_INDEX = -100
FORBIDDEN_GENERATION_TOKENS = (PAD_TOKEN, SOS_TOKEN, UNK_TOKEN)

EncoderContext = tuple[Tensor, Tensor, Tensor, Tensor]
DecodeStepOutput = tuple[Tensor, Tensor, Tensor | None]


def validate_positive_dimension(value: int, name: str) -> None:
    """Проверяет, что размерность является положительным целым числом (>= 1).
    Вход: целое value и имя параметра name. Выход: None (или ValueError).
    """
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")


def resolve_attention_dimension(
    hidden_dimension: int, num_heads: int, attention_dimension: int | None
) -> int:
    """Вычисляет и валидирует суммарную размерность внимания, кратную num_heads.
    Вход: hidden_dimension, num_heads, опциональный attention_dimension. Выход: итоговый attention_dimension.
    """
    validate_positive_dimension(hidden_dimension, "hidden_dimension")
    validate_positive_dimension(num_heads, "num_heads")
    if attention_dimension is None:
        return math.ceil(hidden_dimension / num_heads) * num_heads
    if attention_dimension < 1 or attention_dimension % num_heads != 0:
        raise ValueError(
            f"attention_dimension ({attention_dimension}) must divide by num_heads ({num_heads})."
        )
    return attention_dimension


def scaled_dot_product_attention(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    padding_mask: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Вычисляет масштабируемое скалярное внимание softmax(Q K^T / scale) V с маскированием.
    Вход: queries (..., L_q, D), keys/values (..., L_k, D), bool padding_mask, scale. Выход: (weights, context).
    """
    attention_scores = torch.matmul(queries, keys.transpose(-2, -1)) / scale
    boolean_mask = padding_mask.to(dtype=torch.bool)
    while boolean_mask.ndim < attention_scores.ndim:
        boolean_mask = boolean_mask.unsqueeze(1)
    mask_fill_value = torch.finfo(attention_scores.dtype).min
    attention_weights = torch.softmax(
        attention_scores.masked_fill(boolean_mask, mask_fill_value), dim=-1
    )
    attention_weights = attention_weights.masked_fill(boolean_mask, 0.0)
    return attention_weights, torch.matmul(attention_weights, values)


def split_attention_heads(
    tensor: Tensor, num_heads: int, head_dimension: int
) -> Tensor:
    """Разделяет последнюю ось тензора (B, T, H * D_h) на головы внимания (B, H, T, D_h).
    Вход: tensor (B, T, D), num_heads, head_dimension. Выход: тензор (B, H, T, D_h).
    """
    batch_size, sequence_length, _ = tensor.shape
    return tensor.reshape(
        batch_size, sequence_length, num_heads, head_dimension
    ).transpose(1, 2)


def merge_attention_heads(tensor: Tensor, attention_dimension: int) -> Tensor:
    """Объединяет головы внимания (B, H, T, D_h) обратно в тензор (B, T, H * D_h).
    Вход: tensor (B, H, T, D_h), attention_dimension. Выход: тензор (B, T, D).
    """
    batch_size, _, sequence_length, _ = tensor.shape
    return (
        tensor.transpose(1, 2)
        .contiguous()
        .reshape(batch_size, sequence_length, attention_dimension)
    )


class PositionalEncoding(nn.Module):
    """Синусоидальное (sin/cos) или обучаемое позиционное кодирование с поддержкой пошагового offset."""

    def __init__(
        self,
        embedding_dimension: int,
        maximum_sequence_length: int = DEFAULT_MAXIMUM_SEQUENCE_LENGTH,
        learnable: bool = False,
    ) -> None:
        """Инициализирует таблицу синусоидальных или обучаемых позиционных векторов.
        Вход: embedding_dimension, maximum_sequence_length, learnable. Выход: None.
        """
        super().__init__()
        self.learnable = learnable
        if learnable:
            self.table = nn.Embedding(maximum_sequence_length, embedding_dimension)
            return
        positions = torch.arange(maximum_sequence_length, dtype=torch.float).unsqueeze(
            1
        )
        frequency_scale = torch.exp(
            torch.arange(0, embedding_dimension, 2, dtype=torch.float)
            * (-math.log(10000.0) / embedding_dimension)
        )
        encoding_table = torch.zeros(maximum_sequence_length, embedding_dimension)
        encoding_table[:, 0::2] = torch.sin(positions * frequency_scale)
        encoding_table[:, 1::2] = torch.cos(
            positions * frequency_scale[: embedding_dimension // 2]
        )
        self.register_buffer("sinusoidal_table", encoding_table.unsqueeze(0))

    def forward(self, embeddings: Tensor, offset: int = 0) -> Tensor:
        """Прибавляет позиционные кодировки к тензору эмбеддингов начиная с позиции offset.
        Вход: embeddings (B, T, D), сдвиг offset >= 0. Выход: тензор (B, T, D).
        """
        sequence_length = embeddings.size(1)
        capacity = (
            self.table.num_embeddings
            if self.learnable
            else self.sinusoidal_table.size(1)
        )
        if offset + sequence_length > capacity:
            raise ValueError(
                f"Position ({offset + sequence_length}) exceeds limit ({capacity})."
            )
        if self.learnable:
            position_indices = torch.arange(
                offset, offset + sequence_length, device=embeddings.device
            )
            return embeddings + self.table(position_indices.unsqueeze(0))
        return (
            embeddings + self.sinusoidal_table[:, offset : offset + sequence_length, :]
        )


class RNNEncoderLM(nn.Module):
    """Языковая модель и энкодер на базе GRU с упаковкой паддингов и опциональным PositionalEncoding."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int,
        hidden_dimension: int,
        padding_index: int,
        positional_encoding: nn.Module | None = None,
    ) -> None:
        """Инициализирует эмбеддинги, GRU-слой и линейную проекцию словаря.
        Вход: vocabulary_size, embedding_dimension, hidden_dimension, padding_index, positional_encoding. Выход: None.
        """
        super().__init__()
        self.padding_index = padding_index
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_dimension, padding_idx=padding_index
        )
        self.positional_encoding = positional_encoding
        self.recurrent_layer = nn.GRU(
            embedding_dimension, hidden_dimension, batch_first=True
        )
        self.output_projection = nn.Linear(hidden_dimension, vocabulary_size)

    def encode(
        self, source_tokens: Tensor, hidden_state: Tensor | None = None, offset: int = 0
    ) -> tuple[Tensor, Tensor]:
        """Кодирует входную последовательность с маскированием паддингов и pack_padded_sequence.
        Вход: source_tokens (B, T), hidden_state, offset. Выход: (encoder_outputs (B, T, H), final_hidden (1, B, H)).
        """
        valid_mask = source_tokens != self.padding_index
        embeddings = self.embedding(source_tokens)
        if self.positional_encoding is not None:
            embeddings = self.positional_encoding(embeddings, offset=offset)
        embeddings = embeddings * valid_mask.unsqueeze(-1)
        if hidden_state is not None:
            return self.recurrent_layer(embeddings, hidden_state)
        sequence_lengths = valid_mask.sum(dim=1).clamp(min=1).cpu()
        packed_embeddings = nn.utils.rnn.pack_padded_sequence(
            embeddings, sequence_lengths, batch_first=True, enforce_sorted=False
        )
        packed_outputs, final_hidden = self.recurrent_layer(packed_embeddings)
        unpacked_outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=source_tokens.size(1)
        )
        return unpacked_outputs * valid_mask.unsqueeze(-1), final_hidden

    def forward(
        self, source_tokens: Tensor, hidden_state: Tensor | None = None, offset: int = 0
    ) -> tuple[Tensor, Tensor]:
        """Вычисляет логиты следующего токена и скрытое состояние GRU.
        Вход: source_tokens (B, T), hidden_state, offset. Выход: (logits (B, T, V), hidden_state (1, B, H)).
        """
        encoder_outputs, final_hidden = self.encode(
            source_tokens, hidden_state=hidden_state, offset=offset
        )
        return self.output_projection(encoder_outputs), final_hidden


def _sample_encoder_name(
    model: nn.Module,
    index_to_char: dict[int, str],
    start_token_index: int,
    end_token_index: int,
    blocked_indices: list[int],
    maximum_sequence_length: int,
    device: torch.device,
) -> str:
    """Генерирует одно имя авторегрессионным сэмплированием из RNNEncoderLM.
    Вход: модель, словарь, границы SOS/EOS, запрещённые индексы, max_len, device. Выход: строка имени.
    """
    current_token = torch.tensor([[start_token_index]], dtype=torch.long, device=device)
    hidden_state: Tensor | None = None
    generated_chars: list[str] = []
    for step_index in range(maximum_sequence_length):
        logits, hidden_state = model(current_token, hidden_state, offset=step_index)
        step_logits = logits[:, -1, :].clone()
        if blocked_indices:
            step_logits[:, blocked_indices] = -float("inf")
        next_token_index = int(
            torch.multinomial(torch.softmax(step_logits, dim=-1), 1).item()
        )
        if next_token_index == end_token_index:
            break
        generated_chars.append(index_to_char.get(next_token_index, ""))
        current_token = torch.tensor(
            [[next_token_index]], dtype=torch.long, device=device
        )
    return "".join(generated_chars)


@torch.no_grad()
def generate_encoder_names(
    model: nn.Module,
    index_to_char: dict[int, str],
    char_to_index: dict[str, int],
    num_names: int = 10,
    maximum_sequence_length: int = DEFAULT_MAXIMUM_SEQUENCE_LENGTH,
    device: torch.device = torch.device("cpu"),
) -> list[str]:
    """Генерирует список имён из языковой модели RNNEncoderLM без спецтокенов.
    Вход: модель, index_to_char, char_to_index, num_names, maximum_sequence_length, device. Выход: список имён.
    """
    was_training = model.training
    model.eval()
    start_token_index, end_token_index = (
        char_to_index[SOS_TOKEN],
        char_to_index[EOS_TOKEN],
    )
    blocked_indices = [
        char_to_index[token]
        for token in FORBIDDEN_GENERATION_TOKENS
        if token in char_to_index
    ]
    try:
        return [
            _sample_encoder_name(
                model,
                index_to_char,
                start_token_index,
                end_token_index,
                blocked_indices,
                maximum_sequence_length,
                device,
            )
            for _ in range(num_names)
        ]
    finally:
        model.train(was_training)


generate_names = generate_encoder_names


class _BaseGRUDecoder(nn.Module):
    """Базовый декодер на основе GRU с эмбеддингами и опциональным позиционным кодированием."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int,
        hidden_dimension: int,
        padding_index: int,
        positional_encoding: nn.Module | None = None,
    ) -> None:
        """Инициализирует слой эмбеддингов и сохраняет размерность скрытого состояния.
        Вход: vocabulary_size, embedding_dimension, hidden_dimension, padding_index, positional_encoding. Выход: None.
        """
        super().__init__()
        for parameter_name, parameter_value in (
            ("vocabulary_size", vocabulary_size),
            ("embedding_dimension", embedding_dimension),
            ("hidden_dimension", hidden_dimension),
        ):
            validate_positive_dimension(parameter_value, parameter_name)
        self.hidden_dimension = hidden_dimension
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_dimension, padding_idx=padding_index
        )
        self.positional_encoding = positional_encoding

    def _init_gru(self, input_dimension: int, vocabulary_size: int) -> None:
        """Создаёт GRU-ячейку и выходную линейную проекцию на словарь.
        Вход: input_dimension и vocabulary_size. Выход: None.
        """
        self.recurrent_layer = nn.GRU(
            input_dimension, self.hidden_dimension, batch_first=True
        )
        self.output_projection = nn.Linear(self.hidden_dimension, vocabulary_size)

    def _embed(self, target_tokens: Tensor, offset: int = 0) -> Tensor:
        """Преобразует индексы целевых токенов в эмбеддинги с позиционным кодированием.
        Вход: target_tokens (B, T), offset. Выход: тензор (B, T, E).
        """
        embeddings = self.embedding(target_tokens)
        if self.positional_encoding is not None:
            return self.positional_encoding(embeddings, offset=offset)
        return embeddings


class RNNDecoder(_BaseGRUDecoder):
    """Рекуррентный декодер без механизма внимания для базового Seq2Seq."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int,
        hidden_dimension: int,
        padding_index: int,
        positional_encoding: nn.Module | None = None,
    ) -> None:
        """Инициализирует GRU-декодер без контекстного вектора внимания.
        Вход: vocabulary_size, embedding_dimension, hidden_dimension, padding_index, positional_encoding. Выход: None.
        """
        super().__init__(
            vocabulary_size,
            embedding_dimension,
            hidden_dimension,
            padding_index,
            positional_encoding,
        )
        self._init_gru(embedding_dimension, vocabulary_size)

    def forward(
        self, target_tokens: Tensor, hidden_state: Tensor, offset: int = 0
    ) -> tuple[Tensor, Tensor]:
        """Выполняет шаг декодирования GRU без внимания.
        Вход: target_tokens (B, T), hidden_state (1, B, H), offset. Выход: (logits (B, T, V), hidden_state (1, B, H)).
        """
        decoder_outputs, updated_hidden = self.recurrent_layer(
            self._embed(target_tokens, offset), hidden_state
        )
        return self.output_projection(decoder_outputs), updated_hidden


class _BaseAttentionDecoder(_BaseGRUDecoder):
    """Базовый GRU-декодер с проекциями Q/K/V и конкатенацией контекста внимания."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int,
        hidden_dimension: int,
        padding_index: int,
        attention_dimension: int,
        positional_encoding: nn.Module | None = None,
        use_context_projection: bool = False,
    ) -> None:
        """Инициализирует проекции Q/K/V, опциональную проекцию контекста и GRU.
        Вход: размеры словаря/эмбеддинга/скрытого слоя/внимания, padding_index, pe, use_context_projection. Выход: None.
        """
        super().__init__(
            vocabulary_size,
            embedding_dimension,
            hidden_dimension,
            padding_index,
            positional_encoding,
        )
        self.query_projection = nn.Linear(
            embedding_dimension, attention_dimension, bias=False
        )
        self.key_projection = nn.Linear(
            hidden_dimension, attention_dimension, bias=False
        )
        self.value_projection = nn.Linear(
            hidden_dimension, attention_dimension, bias=False
        )
        if use_context_projection:
            self.context_projection = nn.Linear(
                attention_dimension, hidden_dimension, bias=False
            )
        self._init_gru(embedding_dimension + hidden_dimension, vocabulary_size)

    def _project_keys_values(
        self,
        encoder_outputs: Tensor,
        projected_keys: Tensor | None,
        projected_values: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Возвращает предвычисленные или свежие проекции ключей и значений энкодера.
        Вход: encoder_outputs (B, L, H), projected_keys, projected_values. Выход: (keys, values).
        """
        keys = (
            self.key_projection(encoder_outputs)
            if projected_keys is None
            else projected_keys
        )
        values = (
            self.value_projection(encoder_outputs)
            if projected_values is None
            else projected_values
        )
        return keys, values

    def _attend(
        self,
        target_embeddings: Tensor,
        encoder_outputs: Tensor,
        padding_mask: Tensor,
        projected_keys: Tensor | None = None,
        projected_values: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Вычисляет веса внимания и контекстный вектор (реализуется в подклассах).
        Вход: target_embeddings, encoder_outputs, padding_mask, projected_keys/values. Выход: (weights, context).
        """
        raise NotImplementedError

    def decode_step(
        self,
        target_tokens: Tensor,
        hidden_state: Tensor,
        encoder_outputs: Tensor,
        padding_mask: Tensor,
        offset: int = 0,
        projected_keys: Tensor | None = None,
        projected_values: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Выполняет шаг декодирования с возвратом логитов, нового состояния и весов внимания.
        Вход: target_tokens, hidden_state, encoder_outputs, padding_mask, offset, projected_keys/values. Выход: 3 тензора.
        """
        target_embeddings = self._embed(target_tokens, offset)
        attention_weights, context_vector = self._attend(
            target_embeddings,
            encoder_outputs,
            padding_mask,
            projected_keys,
            projected_values,
        )
        decoder_outputs, updated_hidden = self.recurrent_layer(
            torch.cat([target_embeddings, context_vector], dim=-1), hidden_state
        )
        return (
            self.output_projection(decoder_outputs),
            updated_hidden,
            attention_weights,
        )

    def forward(
        self,
        target_tokens: Tensor,
        hidden_state: Tensor,
        encoder_outputs: Tensor,
        padding_mask: Tensor,
        offset: int = 0,
        projected_keys: Tensor | None = None,
        projected_values: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Выполняет прямой проход декодера с вниманием без возврата весов.
        Вход: target_tokens, hidden_state, encoder_outputs, padding_mask, offset, projected_keys/values. Выход: 2 тензора.
        """
        return self.decode_step(
            target_tokens,
            hidden_state,
            encoder_outputs,
            padding_mask,
            offset,
            projected_keys,
            projected_values,
        )[:2]


class AttentionDecoder(_BaseAttentionDecoder):
    """GRU-декодер с одноглавым масштабируемым скалярным вниманием (Scaled Dot-Product Attention)."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int,
        hidden_dimension: int,
        padding_index: int,
        positional_encoding: nn.Module | None = None,
    ) -> None:
        """Инициализирует одноглавый декодер внимания.
        Вход: vocabulary_size, embedding_dimension, hidden_dimension, padding_index, positional_encoding. Выход: None.
        """
        super().__init__(
            vocabulary_size,
            embedding_dimension,
            hidden_dimension,
            padding_index,
            hidden_dimension,
            positional_encoding,
        )

    def _attend(
        self,
        target_embeddings: Tensor,
        encoder_outputs: Tensor,
        padding_mask: Tensor,
        projected_keys: Tensor | None = None,
        projected_values: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Вычисляет одноглавое скалярное внимание декодера к выходам энкодера.
        Вход: target_embeddings (B, T, E), encoder_outputs (B, L, H), padding_mask. Выход: (weights, context).
        """
        keys, values = self._project_keys_values(
            encoder_outputs, projected_keys, projected_values
        )
        return scaled_dot_product_attention(
            self.query_projection(target_embeddings),
            keys,
            values,
            padding_mask,
            math.sqrt(self.hidden_dimension),
        )


class MultiHeadAttentionDecoder(_BaseAttentionDecoder):
    """GRU-декодер с многоголовым вниманием (Multi-Head Attention, по умолчанию n_heads=3)."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int,
        hidden_dimension: int,
        padding_index: int,
        num_heads: int = DEFAULT_NUM_HEADS,
        attention_dimension: int | None = None,
        positional_encoding: nn.Module | None = None,
    ) -> None:
        """Инициализирует многоголовый декодер внимания с выходной проекцией контекста.
        Вход: размеры словаря/эмбеддинга/скрытого слоя, padding_index, num_heads, attention_dimension, pe. Выход: None.
        """
        resolved_dimension = resolve_attention_dimension(
            hidden_dimension, num_heads, attention_dimension
        )
        super().__init__(
            vocabulary_size,
            embedding_dimension,
            hidden_dimension,
            padding_index,
            resolved_dimension,
            positional_encoding,
            use_context_projection=True,
        )
        self.num_heads, self.attention_dimension = num_heads, resolved_dimension
        self.head_dimension = resolved_dimension // num_heads
        self.scale_factor = math.sqrt(self.head_dimension)

    def _attend(
        self,
        target_embeddings: Tensor,
        encoder_outputs: Tensor,
        padding_mask: Tensor,
        projected_keys: Tensor | None = None,
        projected_values: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Вычисляет многоголовое внимание и проецирует объединённый контекст в hidden_dimension.
        Вход: target_embeddings, encoder_outputs, padding_mask, projected_keys/values. Выход: (weights, context).
        """
        raw_keys, raw_values = self._project_keys_values(
            encoder_outputs, projected_keys, projected_values
        )
        queries, keys, values = (
            split_attention_heads(projection, self.num_heads, self.head_dimension)
            for projection in (
                self.query_projection(target_embeddings),
                raw_keys,
                raw_values,
            )
        )
        attention_weights, head_contexts = scaled_dot_product_attention(
            queries, keys, values, padding_mask, self.scale_factor
        )
        merged_context = merge_attention_heads(head_contexts, self.attention_dimension)
        return attention_weights, self.context_projection(merged_context)


class _BaseSeq2Seq(nn.Module):
    """Базовый Encoder-Decoder Seq2Seq с заморозкой энкодера и жадным декодированием."""

    def __init__(
        self, encoder: nn.Module, decoder: nn.Module, device: torch.device | None = None
    ) -> None:
        """Сохраняет энкодер/декодер и замораживает веса предобученного энкодера.
        Вход: encoder, decoder, опциональный device. Выход: None.
        """
        super().__init__()
        self.encoder, self.decoder, self.device = encoder, decoder, device
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

    def _prepare_decoding_state(
        self, source_tokens: Tensor
    ) -> tuple[Tensor, EncoderContext | None]:
        """Кодирует входную последовательность и возвращает начальное состояние декодера.
        Вход: source_tokens (B, L). Выход: (initial_hidden, encoder_context или None).
        """
        _, encoder_hidden = self.encoder.encode(source_tokens)
        return encoder_hidden, None

    def _decode_attention_step(
        self,
        target_tokens: Tensor,
        hidden_state: Tensor,
        encoder_context: EncoderContext,
        step_index: int,
        collect_attention: bool,
    ) -> DecodeStepOutput:
        """Выполняет шаг декодирования с вниманием и опциональным сбором весов.
        Вход: target_tokens, hidden_state, encoder_context, step_index, collect_attention. Выход: DecodeStepOutput.
        """
        encoder_outputs, padding_mask, projected_keys, projected_values = (
            encoder_context
        )
        decoder_callable = (
            self.decoder.decode_step if collect_attention else self.decoder
        )
        logits, updated_hidden, *optional_attention = decoder_callable(
            target_tokens,
            hidden_state,
            encoder_outputs,
            padding_mask,
            offset=step_index,
            projected_keys=projected_keys,
            projected_values=projected_values,
        )
        attention_weights = (
            optional_attention[0].detach().cpu() if optional_attention else None
        )
        return logits, updated_hidden, attention_weights

    def _dispatch_decode_step(
        self,
        target_tokens: Tensor,
        hidden_state: Tensor,
        encoder_context: EncoderContext | None,
        step_index: int,
        collect_attention: bool = False,
    ) -> DecodeStepOutput:
        """Маршрутизирует шаг декодирования между обычным RNNDecoder и декодерами с вниманием.
        Вход: target_tokens, hidden_state, encoder_context, step_index, collect_attention. Выход: DecodeStepOutput.
        """
        if encoder_context is None:
            logits, updated_hidden = self.decoder(
                target_tokens, hidden_state, offset=step_index
            )
            return logits, updated_hidden, None
        return self._decode_attention_step(
            target_tokens, hidden_state, encoder_context, step_index, collect_attention
        )

    def forward(self, source_tokens: Tensor, target_tokens: Tensor) -> Tensor:
        """Выполняет прямой проход обучения (teacher forcing) для пары последовательностей.
        Вход: source_tokens (B, L_src), target_tokens (B, L_tgt). Выход: logits (B, L_tgt, V_tgt).
        """
        hidden_state, encoder_context = self._prepare_decoding_state(source_tokens)
        return self._dispatch_decode_step(
            target_tokens, hidden_state, encoder_context, 0
        )[0]

    def _run_autoregressive_decoding(
        self,
        initial_hidden: Tensor,
        start_token_index: int,
        end_token_index: int,
        maximum_sequence_length: int,
        encoder_context: EncoderContext | None = None,
        collect_attention: bool = False,
    ) -> tuple[list[int], list[Tensor]]:
        """Выполняет жадное авторегрессионное декодирование (argmax) до <EOS> или max_len.
        Вход: initial_hidden, границы SOS/EOS, maximum_sequence_length, encoder_context, collect_attention. Выход: кортеж.
        """
        runtime_device = initial_hidden.device
        generated_indices, hidden_state = [start_token_index], initial_hidden
        step_attention_tensors: list[Tensor] = []
        for step_index in range(maximum_sequence_length):
            current_token = torch.tensor(
                [[generated_indices[-1]]], dtype=torch.long, device=runtime_device
            )
            logits, hidden_state, attention_weights = self._dispatch_decode_step(
                current_token,
                hidden_state,
                encoder_context,
                step_index,
                collect_attention,
            )
            if attention_weights is not None:
                step_attention_tensors.append(attention_weights)
            predicted_index = int(logits.argmax(dim=-1).item())
            generated_indices.append(predicted_index)
            if predicted_index == end_token_index:
                break
        return generated_indices[1:], step_attention_tensors

    @torch.no_grad()
    def run_inference_decoding(
        self,
        source_tokens: Tensor,
        start_token_index: int,
        end_token_index: int,
        maximum_sequence_length: int = DEFAULT_MAXIMUM_TRANSLATION_LENGTH,
        collect_attention: bool = False,
    ) -> tuple[list[int], list[Tensor]]:
        """Переводит модель в eval(), выполняет жадный инференс и восстанавливает режим обучения.
        Вход: source_tokens (1, L), границы SOS/EOS, maximum_sequence_length, collect_attention. Выход: (ids, weights).
        """
        was_training = self.training
        self.eval()
        try:
            source_on_device = source_tokens.to(next(self.parameters()).device)
            initial_hidden, encoder_context = self._prepare_decoding_state(
                source_on_device
            )
            return self._run_autoregressive_decoding(
                initial_hidden,
                start_token_index,
                end_token_index,
                maximum_sequence_length,
                encoder_context,
                collect_attention,
            )
        finally:
            self.train(was_training)

    def translate(
        self,
        source_tokens: Tensor,
        start_token_index: int,
        end_token_index: int,
        maximum_sequence_length: int = DEFAULT_MAXIMUM_TRANSLATION_LENGTH,
    ) -> list[int]:
        """Возвращает список предсказанных индексов токенов перевода для одной последовательности.
        Вход: source_tokens (1, L), start_token_index, end_token_index, maximum_sequence_length. Выход: list[int].
        """
        return self.run_inference_decoding(
            source_tokens, start_token_index, end_token_index, maximum_sequence_length
        )[0]


class Seq2Seq(_BaseSeq2Seq):
    """Базовая модель Seq2Seq без механизма внимания."""


class AttentionSeq2Seq(_BaseSeq2Seq):
    """Модель Seq2Seq с механизмом внимания и кэшированием проекций ключей/значений."""

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        device: torch.device | None = None,
        source_padding_index: int = 0,
    ) -> None:
        """Инициализирует модель Seq2Seq с вниманием и индексом паддинга источника.
        Вход: encoder, decoder, device, source_padding_index. Выход: None.
        """
        super().__init__(encoder, decoder, device)
        self.source_padding_index = source_padding_index

    def _prepare_decoding_state(
        self, source_tokens: Tensor
    ) -> tuple[Tensor, EncoderContext]:
        """Вычисляет состояния энкодера, маску паддинга и проекции K/V один раз на последовательность.
        Вход: source_tokens (B, L). Выход: (encoder_hidden, (outputs, padding_mask, keys, values)).
        """
        encoder_outputs, encoder_hidden = self.encoder.encode(source_tokens)
        padding_mask = source_tokens == self.source_padding_index
        projected_keys = self.decoder.key_projection(encoder_outputs)
        projected_values = self.decoder.value_projection(encoder_outputs)
        return encoder_hidden, (
            encoder_outputs,
            padding_mask,
            projected_keys,
            projected_values,
        )


def build_padding_mask(tokens: Tensor, padding_index: int) -> Tensor:
    """Строит 4D bool-маску паддинга (B, 1, 1, T) для слоёв Transformer.
    Вход: 2D-тензор tokens (B, T) и padding_index. Выход: bool-маска (B, 1, 1, T).
    """
    if tokens.ndim != 2 or not tokens.size(1):
        raise ValueError(f"Expected non-empty 2D tokens, got {tuple(tokens.shape)}.")
    return (tokens == padding_index)[:, None, None, :]


def build_causal_mask(sequence_length: int, device: torch.device) -> Tensor:
    """Строит верхнетреугольную каузальную маску (1, 1, T, T) для авторегрессионного декодера.
    Вход: sequence_length >= 1 и device. Выход: bool-маска (1, 1, T, T).
    """
    validate_positive_dimension(sequence_length, "sequence_length")
    upper_triangle = torch.ones(
        (sequence_length, sequence_length), dtype=torch.bool, device=device
    )
    return torch.triu(upper_triangle, diagonal=1)[None, None]


def combine_target_masks(tokens: Tensor, padding_index: int) -> Tensor:
    """Объединяет маску паддинга и каузальную маску целевой последовательности.
    Вход: целевые tokens (B, T) и padding_index. Выход: bool-маска (B, 1, T, T).
    """
    return build_padding_mask(tokens, padding_index) | build_causal_mask(
        tokens.size(1), tokens.device
    )


class TokenPositionalEmbedding(nn.Module):
    """Масштабируемый слой эмбеддингов с синусоидальным позиционным кодированием и dropout."""

    def __init__(
        self, vocab_size: int, dim: int, pad_idx: int, dropout: float = 0.1
    ) -> None:
        """Инициализирует эмбеддинги с масштабом sqrt(dim) и синусоидальный PositionalEncoding.
        Вход: vocab_size, dim, pad_idx, dropout. Выход: None.
        """
        super().__init__()
        validate_positive_dimension(vocab_size, "vocab_size")
        validate_positive_dimension(dim, "dim")
        self.scale = math.sqrt(dim)
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(dim, learnable=False)
        self.embedding_dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        """Преобразует индексы токенов в позиционно-закодированные эмбеддинги.
        Вход: tokens (B, T). Выход: тензор (B, T, D).
        """
        scaled_embeddings = self.embedding(tokens) * self.scale
        return self.embedding_dropout(
            self.positional_encoding(scaled_embeddings, offset=0)
        )


class MultiHeadTransformerAttention(nn.Module):
    """Многоголовое внимание Transformer (Self-Attention и Cross-Attention)."""

    def __init__(
        self, model_dim: int, num_heads: int, attn_dim: int | None = None
    ) -> None:
        """Инициализирует линейные проекции Q, K, V и выходную проекцию без смещений.
        Вход: model_dim, num_heads, опциональный attn_dim. Выход: None.
        """
        super().__init__()
        self.dim = resolve_attention_dimension(model_dim, num_heads, attn_dim)
        self.heads, self.head_dim = num_heads, self.dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.query_projection, self.key_projection, self.value_projection = (
            nn.Linear(model_dim, self.dim, bias=False) for _ in range(3)
        )
        self.output_projection = nn.Linear(self.dim, model_dim, bias=False)

    def forward(
        self, queries: Tensor, key_values: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Выполняет многоголовое внимание между queries (B, T_q, D) и key_values (B, T_k, D).
        Вход: queries, key_values, опциональная bool-маска. Выход: (output (B, T_q, D), weights (B, H, T_q, T_k)).
        """
        if (
            queries.ndim != 3
            or key_values.ndim != 3
            or queries.size(0) != key_values.size(0)
            or not (queries.size(1) and key_values.size(1))
        ):
            raise ValueError(
                f"Invalid shapes: queries={tuple(queries.shape)}, key_values={tuple(key_values.shape)}."
            )
        if mask is None:
            mask = torch.zeros(
                (queries.size(0), 1, 1, key_values.size(1)),
                dtype=torch.bool,
                device=queries.device,
            )
        attention_weights, context = scaled_dot_product_attention(
            split_attention_heads(
                self.query_projection(queries), self.heads, self.head_dim
            ),
            split_attention_heads(
                self.key_projection(key_values), self.heads, self.head_dim
            ),
            split_attention_heads(
                self.value_projection(key_values), self.heads, self.head_dim
            ),
            mask,
            self.scale,
        )
        return self.output_projection(
            merge_attention_heads(context, self.dim)
        ), attention_weights


class PositionwiseFeedForward(nn.Module):
    """Позиционно-независимая двухслойная FFN-сеть с активацией GELU."""

    def __init__(
        self, model_dim: int, ff_dim: int | None = None, dropout: float = 0.1
    ) -> None:
        """Инициализирует FFN-блок model_dim -> ff_dim -> model_dim.
        Вход: model_dim, ff_dim (по умолчанию 4 * model_dim), dropout. Выход: None.
        """
        super().__init__()
        feedforward_dimension = model_dim * 4 if ff_dim is None else ff_dim
        validate_positive_dimension(model_dim, "model_dim")
        validate_positive_dimension(feedforward_dimension, "ff_dim")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        self.network = nn.Sequential(
            nn.Linear(model_dim, feedforward_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dimension, model_dim),
        )

    def forward(self, states: Tensor) -> Tensor:
        """Применяет FFN-преобразование к каждому токену последовательности.
        Вход: states (B, T, D). Выход: тензор (B, T, D).
        """
        return self.network(states)


class _BaseTransformerLayer(nn.Module):
    """Базовый Pre-LN слой Transformer с Self-Attention, FFN и опциональным Cross-Attention."""

    _has_cross: bool = False

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        ff_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        """Инициализирует нормализации, блоки внимания и FFN с residual dropout.
        Вход: model_dim, num_heads, ff_dim, dropout. Выход: None.
        """
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(model_dim)
        self.self_attention = MultiHeadTransformerAttention(model_dim, num_heads)
        self.feedforward_norm = nn.LayerNorm(model_dim)
        self.feedforward = PositionwiseFeedForward(model_dim, ff_dim, dropout)
        self.residual_dropout = nn.Dropout(dropout)
        if self._has_cross:
            self.cross_attention_norm = nn.LayerNorm(model_dim)
            self.cross_attention = MultiHeadTransformerAttention(model_dim, num_heads)

    def _apply_self_attention(self, states: Tensor, mask: Tensor) -> Tensor:
        """Выполняет Pre-LN Self-Attention с остаточным соединением.
        Вход: states (B, T, D), mask. Выход: обновлённые states (B, T, D).
        """
        normalized_states = self.self_attention_norm(states)
        return states + self.residual_dropout(
            self.self_attention(normalized_states, normalized_states, mask)[0]
        )

    def _apply_feedforward(self, states: Tensor) -> Tensor:
        """Выполняет Pre-LN FFN с остаточным соединением.
        Вход: states (B, T, D). Выход: обновлённые states (B, T, D).
        """
        return states + self.residual_dropout(
            self.feedforward(self.feedforward_norm(states))
        )


class TransformerEncoderLayer(_BaseTransformerLayer):
    """Слой энкодера Transformer (Self-Attention + FFN)."""

    def forward(self, states: Tensor, source_mask: Tensor) -> Tensor:
        """Пропускает состояния через Self-Attention и FFN энкодера.
        Вход: states (B, L, D), source_mask (B, 1, 1, L). Выход: тензор (B, L, D).
        """
        return self._apply_feedforward(self._apply_self_attention(states, source_mask))


class TransformerDecoderLayer(_BaseTransformerLayer):
    """Слой декодера Transformer (Causal Self-Attention + Cross-Attention + FFN)."""

    _has_cross = True

    def forward(
        self,
        states: Tensor,
        encoder_outputs: Tensor,
        target_mask: Tensor,
        source_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Выполняет маскированный Self-Attention, Cross-Attention к энкодеру и FFN.
        Вход: states (B, T, D), encoder_outputs (B, L, D), target_mask, source_mask. Выход: (states, cross_weights).
        """
        hidden_states = self._apply_self_attention(states, target_mask)
        cross_context, cross_weights = self.cross_attention(
            self.cross_attention_norm(hidden_states), encoder_outputs, source_mask
        )
        return self._apply_feedforward(
            hidden_states + self.residual_dropout(cross_context)
        ), cross_weights


class _BaseTransformerStack(nn.Module):
    """Базовый стек слоёв Transformer с эмбеддингами и финальной LayerNorm."""

    _layer_cls: type[nn.Module]
    _has_head: bool = False

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        num_heads: int,
        num_layers: int,
        pad_idx: int,
        ff_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        """Инициализирует эмбеддинги, список слоёв, LayerNorm и опциональную выходную голову.
        Вход: vocab_size, dim, num_heads, num_layers, pad_idx, ff_dim, dropout. Выход: None.
        """
        super().__init__()
        validate_positive_dimension(num_layers, "num_layers")
        self.num_heads = num_heads
        self.input_embedding = TokenPositionalEmbedding(
            vocab_size, dim, pad_idx, dropout
        )
        self.layers = nn.ModuleList(
            [
                self._layer_cls(dim, num_heads, ff_dim, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)
        if self._has_head:
            self.output_projection = nn.Linear(dim, vocab_size)


class TransformerEncoder(_BaseTransformerStack):
    """Стек слоёв энкодера Transformer."""

    _layer_cls = TransformerEncoderLayer

    def forward(self, source_tokens: Tensor, source_mask: Tensor) -> Tensor:
        """Кодирует входные токены через стек слоёв энкодера Transformer.
        Вход: source_tokens (B, L), source_mask (B, 1, 1, L). Выход: тензор (B, L, D).
        """
        hidden_states = self.input_embedding(source_tokens)
        for layer in self.layers:
            hidden_states = layer(hidden_states, source_mask)
        return self.final_norm(hidden_states)


class TransformerDecoder(_BaseTransformerStack):
    """Стек слоёв декодера Transformer с выходной проекцией на целевой словарь."""

    _layer_cls, _has_head = TransformerDecoderLayer, True

    def forward(
        self,
        target_tokens: Tensor,
        encoder_outputs: Tensor,
        target_mask: Tensor,
        source_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Декодирует целевые токены с возвратом логитов и весов cross-attention последнего слоя.
        Вход: target_tokens (B, T), encoder_outputs (B, L, D), target_mask, source_mask. Выход: (logits, cross_weights).
        """
        hidden_states, cross_weights = self.input_embedding(target_tokens), None
        for layer in self.layers:
            hidden_states, cross_weights = layer(
                hidden_states, encoder_outputs, target_mask, source_mask
            )
        assert cross_weights is not None
        return self.output_projection(self.final_norm(hidden_states)), cross_weights


class TransformerSeq2Seq(nn.Module):
    """Полная архитектура Encoder-Decoder Transformer для машинного перевода."""

    def __init__(
        self,
        source_vocabulary_size: int,
        target_vocabulary_size: int,
        source_padding_index: int,
        target_padding_index: int,
        model_dimension: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dimension: int | None = None,
        dropout_rate: float = 0.1,
        device: torch.device | None = None,
    ) -> None:
        """Инициализирует энкодер и декодер Transformer с заданными гиперпараметрами.
        Вход: размеры словарей/паддингов, model_dimension, num_heads, num_layers, ff_dim, dropout, device. Выход: None.
        """
        super().__init__()
        self.src_pad, self.tgt_pad = source_padding_index, target_padding_index
        shared_args = (model_dimension, num_heads, num_layers)
        shared_kwargs = (feedforward_dimension, dropout_rate)
        self.encoder = TransformerEncoder(
            source_vocabulary_size, *shared_args, self.src_pad, *shared_kwargs
        )
        self.decoder = TransformerDecoder(
            target_vocabulary_size, *shared_args, self.tgt_pad, *shared_kwargs
        )
        if device is not None:
            self.to(device)

    def encode(self, source_tokens: Tensor) -> tuple[Tensor, Tensor]:
        """Строит маску паддинга и кодирует исходную последовательность.
        Вход: source_tokens (B, L). Выход: (encoder_outputs (B, L, D), source_mask (B, 1, 1, L)).
        """
        source_mask = build_padding_mask(source_tokens, self.src_pad)
        return self.encoder(source_tokens, source_mask), source_mask

    def forward(self, source_tokens: Tensor, target_tokens: Tensor) -> Tensor:
        """Выполняет прямой проход обучения TransformerSeq2Seq с каузальной маской.
        Вход: source_tokens (B, L), target_tokens (B, T). Выход: logits (B, T, V_tgt).
        """
        if (
            source_tokens.ndim != 2
            or target_tokens.ndim != 2
            or source_tokens.size(0) != target_tokens.size(0)
        ):
            raise ValueError(
                f"Invalid 2D shapes: {tuple(source_tokens.shape)}, {tuple(target_tokens.shape)}."
            )
        encoder_outputs, source_mask = self.encode(source_tokens)
        target_mask = combine_target_masks(target_tokens, self.tgt_pad)
        return self.decoder(target_tokens, encoder_outputs, target_mask, source_mask)[0]

    @torch.no_grad()
    def run_inference_decoding(
        self,
        source_tokens: Tensor,
        start_token_index: int,
        end_token_index: int,
        maximum_sequence_length: int = DEFAULT_MAXIMUM_TRANSLATION_LENGTH,
        allow_unbatched: bool = False,
    ) -> tuple[list[int], Tensor | None]:
        """Выполняет жадное авторегрессионное декодирование и возвращает индексы и cross-attention.
        Вход: source_tokens, границы SOS/EOS, maximum_sequence_length, allow_unbatched. Выход: (preds, cross_attn).
        """
        batched_source = (
            source_tokens.unsqueeze(0)
            if allow_unbatched and source_tokens.ndim == 1
            else source_tokens
        )
        if (
            batched_source.ndim != 2
            or batched_source.size(0) != 1
            or maximum_sequence_length < 0
        ):
            raise ValueError(
                f"Invalid source_tokens {tuple(batched_source.shape)} or max_len={maximum_sequence_length}."
            )
        was_training, runtime_device = self.training, next(self.parameters()).device
        self.eval()
        try:
            encoder_outputs, source_mask = self.encode(
                batched_source.to(runtime_device)
            )
            generated_indices, last_cross_attention = [start_token_index], None
            for _ in range(maximum_sequence_length):
                decoder_input = torch.tensor(
                    [generated_indices], dtype=torch.long, device=runtime_device
                )
                target_mask = combine_target_masks(decoder_input, self.tgt_pad)
                logits, cross_attention = self.decoder(
                    decoder_input, encoder_outputs, target_mask, source_mask
                )
                next_token_index, last_cross_attention = (
                    int(logits[0, -1].argmax(-1)),
                    cross_attention[0],
                )
                generated_indices.append(next_token_index)
                if next_token_index == end_token_index:
                    break
            return generated_indices[1:], last_cross_attention
        finally:
            self.train(was_training)

    def translate(
        self,
        source_tokens: Tensor,
        start_token_index: int,
        end_token_index: int,
        maximum_sequence_length: int = DEFAULT_MAXIMUM_TRANSLATION_LENGTH,
    ) -> list[int]:
        """Переводит одну входную последовательность индексов с помощью TransformerSeq2Seq.
        Вход: source_tokens (1, L), start_token_index, end_token_index, maximum_sequence_length. Выход: list[int].
        """
        return self.run_inference_decoding(
            source_tokens, start_token_index, end_token_index, maximum_sequence_length
        )[0]


def get_transformer_cross_attention_matrices(
    model: TransformerSeq2Seq,
    source_tokens: Tensor,
    start_token_index: int,
    end_token_index: int,
    maximum_sequence_length: int = DEFAULT_MAXIMUM_TRANSLATION_LENGTH,
) -> tuple[list[int], np.ndarray]:
    """Извлекает 3D-матрицы cross-attention (H, L_src, L_pred) при переводе в TransformerSeq2Seq.
    Вход: TransformerSeq2Seq, source_tokens, границы SOS/EOS, maximum_sequence_length. Выход: (preds, matrices).
    """
    predicted_indices, attention_tensor = model.run_inference_decoding(
        source_tokens,
        start_token_index,
        end_token_index,
        maximum_sequence_length,
        allow_unbatched=True,
    )
    if attention_tensor is None:
        empty_shape = (model.decoder.num_heads, source_tokens.size(-1), 0)
        return predicted_indices, np.zeros(empty_shape, dtype=np.float32)
    return predicted_indices, attention_tensor.permute(0, 2, 1).detach().cpu().numpy()


def _should_trigger_callback(epoch_index: int, interval: int, force: bool) -> bool:
    """Проверяет условие срабатывания периодического колбэка на текущей эпохе.
    Вход: epoch_index, interval, force. Выход: bool.
    """
    return force or epoch_index == 0 or (epoch_index + 1) % interval == 0


class EarlyStopping:
    """Ранняя остановка обучения с сохранением лучшего state_dict по валидационной ошибке."""

    def __init__(self, patience: int = 5, minimum_delta: float = 0.0) -> None:
        """Инициализирует счётчик терпения и буфер лучших весов модели.
        Вход: patience >= 1, minimum_delta >= 0. Выход: None.
        """
        self.patience, self.minimum_delta = patience, minimum_delta
        self.epochs_without_improvement = 0
        self.best_validation_loss = float("inf")
        self.should_stop = False
        self.best_state_dict: dict[str, Tensor] | None = None

    def __call__(self, validation_loss: float, model: nn.Module) -> None:
        """Обновляет лучшее значение ошибки и решает, пора ли остановить обучение.
        Вход: validation_loss и модель PyTorch. Выход: None.
        """
        if validation_loss < self.best_validation_loss - self.minimum_delta:
            self.best_validation_loss = validation_loss
            self.best_state_dict = copy.deepcopy(model.state_dict())
            self.epochs_without_improvement = 0
            return
        self.epochs_without_improvement += 1
        self.should_stop = self.epochs_without_improvement >= self.patience


class SampleTranslationCallback:
    """Периодически печатает примеры перевода на фиксированных сэмплах train и valid."""

    def __init__(
        self,
        train_dataset: Dataset,
        valid_dataset: Dataset,
        source_index_to_char: dict[int, str],
        target_index_to_char: dict[int, str],
        start_token_index: int,
        end_token_index: int,
        device: torch.device,
        print_every: int = 5,
        num_samples: int = 5,
        random_seed: int = 42,
    ) -> None:
        """Фиксирует случайные индексы сэмплов для мониторинга прогресса перевода.
        Вход: train/valid датасеты, словари символов, SOS/EOS, device, print_every, num_samples, seed. Выход: None.
        """
        validate_positive_dimension(print_every, "print_every")
        self.train_dataset, self.valid_dataset = train_dataset, valid_dataset
        self.src_i2c, self.tgt_i2c = source_index_to_char, target_index_to_char
        self.sos, self.eos, self.device, self.print_every = (
            start_token_index,
            end_token_index,
            device,
            print_every,
        )
        generator = random.Random(random_seed)
        self.train_idx = generator.sample(
            range(len(train_dataset)), min(num_samples, len(train_dataset))
        )
        self.valid_idx = generator.sample(
            range(len(valid_dataset)), min(num_samples, len(valid_dataset))
        )

    def _print_split_samples(
        self, model: nn.Module, dataset: Dataset, sample_indices: list[int], title: str
    ) -> None:
        """Выводит эталонный и предсказанный перевод для выбранных индексов датасета.
        Вход: модель, dataset, sample_indices, заголовок title. Выход: None.
        """
        print(f"\n{title} samples:")
        for sample_index in sample_indices:
            source_tokens, _, target_tokens = dataset[sample_index]
            predicted_indices = model.translate(
                source_tokens.unsqueeze(0).to(self.device), self.sos, self.eos
            )
            source_text = decode_token_indices(source_tokens.tolist(), self.src_i2c)
            expected_text = decode_token_indices(target_tokens.tolist(), self.tgt_i2c)
            predicted_text = decode_token_indices(predicted_indices, self.tgt_i2c)
            print(
                f"{source_text} -> Expected: {expected_text} | Pred: {predicted_text}"
            )

    def __call__(self, model: nn.Module, epoch: int = 0, force: bool = False) -> None:
        """Печатает примеры перевода на train и valid при срабатывании интервала эпохи.
        Вход: модель, номер эпохи epoch, флаг force. Выход: None.
        """
        if not _should_trigger_callback(epoch, self.print_every, force):
            return
        self._print_split_samples(model, self.train_dataset, self.train_idx, "Train")
        self._print_split_samples(model, self.valid_dataset, self.valid_idx, "Valid")


def create_sample_callback(*args, **kwargs) -> SampleTranslationCallback:
    """Фабрика для создания SampleTranslationCallback с пробросом всех аргументов.
    Вход: позиционные и именованные аргументы SampleTranslationCallback. Выход: SampleTranslationCallback.
    """
    return SampleTranslationCallback(*args, **kwargs)


class MultiHeadAttentionPlotCallback:
    """Извлекает матрицы внимания по эпохам и передаёт их в опциональную функцию отрисовки."""

    def __init__(
        self,
        probe_source_indices: Sequence[int],
        source_index_to_char: dict[int, str],
        target_index_to_char: dict[int, str],
        start_token_index: int,
        end_token_index: int,
        plot_every: int = 5,
        plot_fn: Callable[..., None] | None = None,
    ) -> None:
        """Сохраняет тестовое слово, словари токенов и функцию визуализации тепловых карт.
        Вход: probe_source_indices, словари символов, SOS/EOS, plot_every, plot_fn. Выход: None.
        """
        validate_positive_dimension(plot_every, "plot_every")
        self.probe_src = torch.tensor(list(probe_source_indices), dtype=torch.long)
        self.src_labels = [
            source_index_to_char.get(token_id, UNK_TOKEN)
            for token_id in probe_source_indices
        ]
        self.tgt_i2c, self.sos, self.eos, self.plot_every = (
            target_index_to_char,
            start_token_index,
            end_token_index,
            plot_every,
        )
        self.plot_fn = plot_fn
        self.history_matrices: list[tuple[int, list[str], np.ndarray]] = []

    def __call__(self, model: nn.Module, epoch: int = 0, force: bool = False) -> None:
        """Собирает матрицы multi-head attention на эпохе и вызывает plot_fn при наличии.
        Вход: AttentionSeq2Seq, epoch, force. Выход: None.
        """
        if not _should_trigger_callback(epoch, self.plot_every, force):
            return
        if not isinstance(model, AttentionSeq2Seq):
            raise TypeError(f"Expected AttentionSeq2Seq, got {type(model).__name__}.")
        predicted_indices, attention_matrices = (
            get_multihead_attention_alignment_matrices(
                model, self.probe_src, self.sos, self.eos
            )
        )
        predicted_labels = [
            self.tgt_i2c.get(token_id, UNK_TOKEN) for token_id in predicted_indices
        ]
        self.history_matrices.append((epoch + 1, predicted_labels, attention_matrices))
        if self.plot_fn is not None:
            self.plot_fn(
                attention_matrices,
                self.src_labels,
                predicted_labels,
                title_prefix=f"Epoch {epoch + 1}",
            )


def _run_seq2seq_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
) -> float:
    """Выполняет один проход по эпохе для LM, Seq2Seq или Transformer с усреднением по токенам.
    Вход: модель, data_loader, criterion, device, опциональный optimizer. Выход: средний token loss float.
    """
    is_training = optimizer is not None
    model.train(is_training)
    total_loss, total_tokens = 0.0, 0
    ignore_index = getattr(criterion, "ignore_index", DEFAULT_IGNORE_INDEX)
    reduction = getattr(criterion, "reduction", "mean")
    with torch.set_grad_enabled(is_training):
        for batch in data_loader:
            tensors = [tensor.to(device) for tensor in batch]
            model_inputs, target_tokens = tensors[:-1], tensors[-1]
            valid_token_count = int((target_tokens != ignore_index).sum().item())
            if valid_token_count == 0:
                continue
            model_output = model(*model_inputs)
            logits = (
                model_output[0] if isinstance(model_output, tuple) else model_output
            )
            loss = criterion(
                logits.reshape(-1, logits.size(-1)), target_tokens.reshape(-1)
            )
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += (
                loss.item() if reduction == "sum" else loss.item() * valid_token_count
            )
            total_tokens += valid_token_count
    return total_loss / total_tokens if total_tokens > 0 else float("inf")


def evaluate_perplexity(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    """Вычисляет Perplexity модели перевода или LM на переданном DataLoader.
    Вход: модель, loader, criterion, device. Выход: значение перплексии float.
    """
    average_loss = _run_seq2seq_epoch(model, loader, criterion, device, optimizer=None)
    try:
        return math.exp(average_loss)
    except OverflowError:
        return float("inf")


def train_seq2seq_model(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    epochs: int = 50,
    patience: int = 5,
    device: torch.device = torch.device("cpu"),
    sample_callback: Callable[[nn.Module, int], None] | None = None,
    attention_plot_callback: Callable[[nn.Module, int], None] | None = None,
    clear_output_each_epoch: bool = True,
    log_file_path: str | Path | None = None,
    plot_in_notebook: bool = True,
    plot_loss_fn: Callable[[dict[str, list[float]]], None] | None = None,
    verbose: bool = True,
) -> dict[str, list[float]]:
    """Обучает LM/Seq2Seq/Transformer с EarlyStopping, опциональным лог-файлом и отрисовкой.
    Вход: модель, загрузчики, criterion, optimizer, epochs, patience, device, колбэки, verbose. Выход: история лоссов.
    """
    model.to(device)
    history: dict[str, list[float]] = {"train_loss": [], "valid_loss": []}
    early_stopper = EarlyStopping(patience=patience)
    log_buffer = io.StringIO() if log_file_path is not None else None
    stdout_context = (
        redirect_stdout(log_buffer) if log_buffer is not None else nullcontext()
    )
    with stdout_context:
        for epoch_index in range(epochs):
            train_loss = _run_seq2seq_epoch(
                model, train_loader, criterion, device, optimizer
            )
            valid_loss = _run_seq2seq_epoch(
                model, valid_loader, criterion, device, None
            )
            history["train_loss"].append(train_loss)
            history["valid_loss"].append(valid_loss)
            if plot_in_notebook and attention_plot_callback is not None:
                attention_plot_callback(model, epoch_index)
            if verbose or log_buffer is not None:
                print(
                    f"Epoch {epoch_index + 1:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Valid Loss: {valid_loss:.4f}"
                )
            if sample_callback is not None:
                sample_callback(model, epoch_index)
            early_stopper(valid_loss, model)
            if early_stopper.should_stop:
                if verbose or log_buffer is not None:
                    print(f"Early stopping at epoch {epoch_index + 1}")
                break
    if early_stopper.best_state_dict is not None:
        model.load_state_dict(early_stopper.best_state_dict)
    valid_losses = history["valid_loss"]
    best_epoch = (
        min(range(len(valid_losses)), key=valid_losses.__getitem__) + 1
        if valid_losses
        else 0
    )
    summary = f"Best Valid Loss: {early_stopper.best_validation_loss:.4f} at epoch {best_epoch}"
    if log_file_path is not None and log_buffer is not None:
        output_path = Path(log_file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            f"{log_buffer.getvalue()}\n{summary}\n", encoding="utf-8"
        )
    if plot_in_notebook and plot_loss_fn is not None and history["train_loss"]:
        plot_loss_fn(history)
    if valid_losses:
        print(summary)
    return history


train_model = train_seq2seq_model
