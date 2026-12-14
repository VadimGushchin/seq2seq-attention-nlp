"""Рекуррентные модели (Vanilla RNN, GRU, LSTM, Built-in PyTorch), циклы обучения и температурная генерация."""

from collections.abc import Callable

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from src.vocab_and_dataset import (
    EOS_TOKEN,
    PAD_TOKEN,
    SOS_TOKEN,
    UNK_TOKEN,
    decode_token_indices,
)

RecurrentState = Tensor | tuple[Tensor, Tensor]

_BUILTIN_RNN_CLASSES: dict[str, type[nn.RNNBase]] = {
    "rnn": nn.RNN,
    "gru": nn.GRU,
    "lstm": nn.LSTM,
}
_FORBIDDEN_SAMPLE_TOKENS = (PAD_TOKEN, SOS_TOKEN, UNK_TOKEN, " ")


class BaseMultitaskRNN(nn.Module):
    """Базовый класс многозадачных RNN с общим слоем эмбеддингов и головами LM и пола."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int,
        hidden_dimension: int,
        dropout_rate: float = 0.0,
    ) -> None:
        """Инициализирует эмбеддинги, dropout и выходные проекции токенов и пола.
        Вход: vocabulary_size, embedding_dimension, hidden_dimension, dropout_rate. Выход: None.
        """
        super().__init__()
        self.hidden_dimension = hidden_dimension
        self.embedding = nn.Embedding(vocabulary_size, embedding_dimension)
        self.dropout = nn.Dropout(dropout_rate)
        self.token_projection = nn.Linear(hidden_dimension, vocabulary_size)
        self.gender_projection = nn.Linear(hidden_dimension, 1)
        self.sigmoid = nn.Sigmoid()

    def init_state(self, batch_size: int, device: torch.device) -> RecurrentState:
        """Создаёт нулевое начальное скрытое состояние для батча.
        Вход: batch_size и устройство device. Выход: тензор (B, H) или кортеж состояний.
        """
        return torch.zeros(batch_size, self.hidden_dimension, device=device)

    def rnn_step(
        self, step_embedding: Tensor, state: RecurrentState
    ) -> tuple[Tensor, RecurrentState]:
        """Выполняет один временной шаг рекуррентной ячейки.
        Вход: step_embedding (B, E), текущее state. Выход: (выход (B, H), новое state).
        """
        raise NotImplementedError

    def encode_sequence(self, token_indices: Tensor) -> Tensor:
        """Прогоняет последовательность токенов через пошаговое рекуррентное ядро.
        Вход: token_indices (B, T). Выход: тензор скрытых состояний (B, T, H).
        """
        batch_size, sequence_length = token_indices.size()
        state = self.init_state(batch_size, token_indices.device)
        embedded_tokens = self.dropout(self.embedding(token_indices))
        hidden_states: list[Tensor] = []
        for step_index in range(sequence_length):
            step_hidden, state = self.rnn_step(embedded_tokens[:, step_index, :], state)
            hidden_states.append(step_hidden)
        return torch.stack(hidden_states, dim=1)

    def _select_final_state(
        self, token_indices: Tensor, hidden_sequence: Tensor
    ) -> Tensor:
        """Выбирает финальное скрытое состояние для головы классификации пола.
        Вход: token_indices (B, T), hidden_sequence (B, T, H). Выход: вектор (B, H).
        """
        return hidden_sequence[:, -1, :]

    def forward(self, token_indices: Tensor) -> tuple[Tensor, Tensor]:
        """Выполняет прямой проход для языкового моделирования и классификации пола.
        Вход: token_indices (B, T). Выход: token_logits (B, T, V) и gender_probability (B, 1).
        """
        hidden_sequence = self.encode_sequence(token_indices)
        token_logits = self.token_projection(self.dropout(hidden_sequence))
        final_hidden = self._select_final_state(token_indices, hidden_sequence)
        gender_probability = self.sigmoid(
            self.gender_projection(self.dropout(final_hidden))
        )
        return token_logits, gender_probability


MultiTaskSequenceModel = BaseMultitaskRNN


class VanillaRNN(BaseMultitaskRNN):
    """Классическая рекуррентная сеть (Vanilla RNN), реализованная с нуля."""

    def __init__(
        self, vocabulary_size: int, embedding_dimension: int, hidden_dimension: int
    ) -> None:
        """Инициализирует линейные проекции входа и скрытого состояния Vanilla RNN.
        Вход: vocabulary_size, embedding_dimension, hidden_dimension. Выход: None.
        """
        super().__init__(vocabulary_size, embedding_dimension, hidden_dimension)
        self.input_to_hidden = nn.Linear(embedding_dimension, hidden_dimension)
        self.hidden_to_hidden = nn.Linear(hidden_dimension, hidden_dimension)

    def rnn_step(self, step_embedding: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Вычисляет следующее скрытое состояние через tanh(W_ih * x + W_hh * h).
        Вход: step_embedding (B, E), state (B, H). Выход: пара (next_hidden, next_hidden).
        """
        next_hidden = torch.tanh(
            self.input_to_hidden(step_embedding) + self.hidden_to_hidden(state)
        )
        return next_hidden, next_hidden


class CustomGRU(BaseMultitaskRNN):
    """Ячейка Gated Recurrent Unit (GRU), реализованная с нуля."""

    def __init__(
        self, vocabulary_size: int, embedding_dimension: int, hidden_dimension: int
    ) -> None:
        """Инициализирует проекции гейтов сброса, обновления и кандидата состояния GRU.
        Вход: vocabulary_size, embedding_dimension, hidden_dimension. Выход: None.
        """
        super().__init__(vocabulary_size, embedding_dimension, hidden_dimension)
        combined_dimension = embedding_dimension + hidden_dimension
        self.reset_update_projection = nn.Linear(
            combined_dimension, 2 * hidden_dimension
        )
        self.candidate_projection = nn.Linear(combined_dimension, hidden_dimension)

    def rnn_step(self, step_embedding: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Вычисляет шаг GRU с гейтами сброса (reset) и обновления (update).
        Вход: step_embedding (B, E), state (B, H). Выход: пара (next_hidden, next_hidden).
        """
        combined_input = torch.cat((step_embedding, state), dim=1)
        reset_gate, update_gate = torch.sigmoid(
            self.reset_update_projection(combined_input)
        ).chunk(2, dim=1)
        reset_input = torch.cat((step_embedding, reset_gate * state), dim=1)
        candidate_hidden = torch.tanh(self.candidate_projection(reset_input))
        next_hidden = (1.0 - update_gate) * state + update_gate * candidate_hidden
        return next_hidden, next_hidden


class CustomLSTM(BaseMultitaskRNN):
    """Ячейка Long Short-Term Memory (LSTM), реализованная с нуля."""

    def __init__(
        self, vocabulary_size: int, embedding_dimension: int, hidden_dimension: int
    ) -> None:
        """Инициализирует объединённую проекцию четырёх гейтов LSTM.
        Вход: vocabulary_size, embedding_dimension, hidden_dimension. Выход: None.
        """
        super().__init__(vocabulary_size, embedding_dimension, hidden_dimension)
        self.gates_projection = nn.Linear(
            embedding_dimension + hidden_dimension, 4 * hidden_dimension
        )

    def init_state(
        self, batch_size: int, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """Создаёт нулевые начальные состояния (hidden_state, cell_state) для LSTM.
        Вход: batch_size и устройство device. Выход: кортеж двух тензоров (B, H).
        """
        zeros = torch.zeros(batch_size, self.hidden_dimension, device=device)
        return zeros, zeros.clone()

    def rnn_step(
        self, step_embedding: Tensor, state: tuple[Tensor, Tensor]
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Вычисляет шаг LSTM с обновлением ячейки памяти и скрытого состояния.
        Вход: step_embedding (B, E), кортеж (hidden_state, cell_state). Выход: (next_hidden, (next_hidden, next_cell)).
        """
        hidden_state, cell_state = state
        combined_input = torch.cat((step_embedding, hidden_state), dim=1)
        input_raw, forget_raw, candidate_raw, output_raw = self.gates_projection(
            combined_input
        ).chunk(4, dim=1)
        next_cell = torch.sigmoid(forget_raw) * cell_state + torch.sigmoid(
            input_raw
        ) * torch.tanh(candidate_raw)
        next_hidden = torch.sigmoid(output_raw) * torch.tanh(next_cell)
        return next_hidden, (next_hidden, next_cell)


class BuiltinMultitaskRNN(BaseMultitaskRNN):
    """Многозадачная обёртка над встроенными PyTorch nn.RNN, nn.GRU и nn.LSTM с выборкой на <EOS>."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int,
        hidden_dimension: int,
        rnn_type: str = "gru",
        padding_index: int = 0,
        dropout_rate: float = 0.2,
    ) -> None:
        """Инициализирует встроенный рекуррентный слой PyTorch и общие выходные головы.
        Вход: размеры словаря/эмбеддинга/скрытого слоя, rnn_type, padding_index, dropout_rate. Выход: None.
        """
        super().__init__(
            vocabulary_size,
            embedding_dimension,
            hidden_dimension,
            dropout_rate=dropout_rate,
        )
        self.padding_index = padding_index
        self.rnn_type = rnn_type.lower()
        if self.rnn_type not in _BUILTIN_RNN_CLASSES:
            raise ValueError(
                f"Unsupported rnn_type: {rnn_type!r}. Expected one of {tuple(_BUILTIN_RNN_CLASSES)}."
            )
        self.recurrent_layer = _BUILTIN_RNN_CLASSES[self.rnn_type](
            embedding_dimension, hidden_dimension, batch_first=True
        )

    def encode_sequence(self, token_indices: Tensor) -> Tensor:
        """Прогоняет последовательность через встроенное ядро PyTorch.
        Вход: token_indices (B, T). Выход: тензор скрытых состояний (B, T, H).
        """
        embedded_tokens = self.dropout(self.embedding(token_indices))
        hidden_sequence, _ = self.recurrent_layer(embedded_tokens)
        return hidden_sequence

    def _select_final_state(
        self, token_indices: Tensor, hidden_sequence: Tensor
    ) -> Tensor:
        """Извлекает скрытое состояние строго на позиции последнего не-паддинг токена (<EOS>).
        Вход: token_indices (B, T), hidden_sequence (B, T, H). Выход: вектор (B, H).
        """
        last_token_positions = (token_indices != self.padding_index).long().sum(
            dim=1
        ).clamp(min=1) - 1
        batch_indices = torch.arange(token_indices.size(0), device=token_indices.device)
        return hidden_sequence[batch_indices, last_token_positions]


def _apply_optimization_step(loss: Tensor, optimizer: torch.optim.Optimizer) -> None:
    """Выполняет обнуление градиентов, backward и шаг оптимизатора.
    Вход: скалярный loss и optimizer. Выход: None.
    """
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def _compute_single_task_loss(
    model: nn.Module,
    token_batch: Tensor,
    target_batch: Tensor,
    criterion: nn.Module | Callable,
    task_name: str,
) -> Tensor:
    """Вычисляет функцию потерь для однозадачного LM или классификации пола.
    Вход: модель, token_batch (B, T), target_batch (B,), criterion, task_name. Выход: скалярный тензор ошибки.
    """
    if task_name == "language_modeling":
        token_logits, _ = model(token_batch[:, :-1])
        return criterion(token_logits.transpose(1, 2), token_batch[:, 1:])
    if task_name == "gender":
        _, gender_probabilities = model(token_batch)
        return criterion(gender_probabilities, target_batch.unsqueeze(1).float())
    raise ValueError(
        f"Unsupported task_name: {task_name!r}. Expected 'language_modeling' or 'gender'."
    )


def process_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module | Callable,
    device: torch.device,
    task_name: str = "language_modeling",
    is_training: bool = True,
) -> float:
    """Выполняет один проход по эпохе для однозадачного обучения или валидации.
    Вход: модель, data_loader, optimizer, criterion, device, task_name, is_training. Выход: средний loss float.
    """
    model.train(is_training)
    total_loss = 0.0
    with torch.set_grad_enabled(is_training):
        for token_batch, target_batch in data_loader:
            loss = _compute_single_task_loss(
                model,
                token_batch.to(device),
                target_batch.to(device),
                criterion,
                task_name,
            )
            if is_training:
                _apply_optimization_step(loss, optimizer)
            total_loss += loss.item()
    return total_loss / len(data_loader)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module | Callable,
    epochs: int,
    device: torch.device,
    task_name: str = "language_modeling",
    verbose: bool = True,
) -> tuple[list[float], list[float]]:
    """Запускает цикл однозадачного обучения с логированием потерь по эпохам.
    Вход: модель, train/valid загрузчики, optimizer, criterion, epochs, device, task_name, verbose. Выход: (train, valid).
    """
    train_losses, valid_losses = [], []
    for epoch_index in range(epochs):
        train_loss = process_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            task_name=task_name,
            is_training=True,
        )
        valid_loss = process_epoch(
            model,
            valid_loader,
            optimizer,
            criterion,
            device,
            task_name=task_name,
            is_training=False,
        )
        train_losses.append(train_loss)
        valid_losses.append(valid_loss)
        if verbose:
            print(
                f"Epoch [{epoch_index + 1:02d}/{epochs:02d}] | Train Loss: {train_loss:.4f} | Valid Loss: {valid_loss:.4f}"
            )
    return train_losses, valid_losses


def process_multitask_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    language_criterion: nn.Module,
    gender_criterion: nn.Module,
    device: torch.device,
    is_training: bool = True,
) -> tuple[float, float]:
    """Выполняет один проход по эпохе для совместного многозадачного обучения (LM + Gender).
    Вход: модель, data_loader, optimizer, критерии языка и пола, device, is_training. Выход: (lm_loss, gender_loss).
    """
    model.train(is_training)
    total_language_loss, total_gender_loss = 0.0, 0.0
    with torch.set_grad_enabled(is_training):
        for token_batch, target_batch in data_loader:
            token_batch = token_batch.to(device)
            gender_targets = target_batch.to(device).unsqueeze(1).float()
            token_logits, gender_probabilities = model(token_batch)
            language_loss = language_criterion(
                token_logits[:, :-1, :].transpose(1, 2), token_batch[:, 1:]
            )
            gender_loss = gender_criterion(gender_probabilities, gender_targets)
            if is_training:
                _apply_optimization_step(language_loss + gender_loss, optimizer)
            total_language_loss += language_loss.item()
            total_gender_loss += gender_loss.item()
    batch_count = len(data_loader)
    return total_language_loss / batch_count, total_gender_loss / batch_count


def train_multitask(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    language_criterion: nn.Module,
    gender_criterion: nn.Module,
    epochs: int,
    device: torch.device,
    verbose: bool = True,
) -> dict[str, list[float]]:
    """Запускает цикл многозадачного обучения с раздельным сохранением истории обоих лоссов.
    Вход: модель, train/valid загрузчики, optimizer, критерии языка и пола, epochs, device, verbose. Выход: история.
    """
    history: dict[str, list[float]] = {
        "train_lm": [],
        "valid_lm": [],
        "train_gender": [],
        "valid_gender": [],
    }
    for epoch_index in range(epochs):
        train_language_loss, train_gender_loss = process_multitask_epoch(
            model,
            train_loader,
            optimizer,
            language_criterion,
            gender_criterion,
            device,
            is_training=True,
        )
        valid_language_loss, valid_gender_loss = process_multitask_epoch(
            model,
            valid_loader,
            optimizer,
            language_criterion,
            gender_criterion,
            device,
            is_training=False,
        )
        history["train_lm"].append(train_language_loss)
        history["valid_lm"].append(valid_language_loss)
        history["train_gender"].append(train_gender_loss)
        history["valid_gender"].append(valid_gender_loss)
        if verbose:
            print(
                f"Epoch [{epoch_index + 1:02d}/{epochs:02d}] | "
                f"LM Loss (T/V): {train_language_loss:.4f} / {valid_language_loss:.4f} | "
                f"Gender BCE (T/V): {train_gender_loss:.4f} / {valid_gender_loss:.4f}"
            )
    return history


@torch.no_grad()
def generate_names(
    model: nn.Module,
    token_to_index: dict[str, int],
    index_to_token: dict[int, str],
    sample_count: int = 10,
    prefix: str = "",
    max_length: int = 20,
    temperature: float = 0.8,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Выполняет стохастическую генерацию имён с поддержкой префикса, температуры и маскированием спецтокенов.
    Вход: модель, словари токенов, sample_count, prefix, max_length, temperature, device. Выход: список имён.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    was_training = model.training
    model.eval()
    generated_names: list[str] = []
    start_tokens = [
        token_to_index[SOS_TOKEN],
        *(token_to_index[char] for char in prefix if char in token_to_index),
    ]
    end_token_index = token_to_index[EOS_TOKEN]
    blocked_indices = [
        token_to_index[token]
        for token in _FORBIDDEN_SAMPLE_TOKENS
        if token in token_to_index
    ]
    try:
        for _ in range(sample_count):
            current_tokens = list(start_tokens)
            for _ in range(max(max_length - len(current_tokens), 0)):
                input_tensor = torch.tensor(
                    [current_tokens], dtype=torch.long, device=device
                )
                token_logits, _ = model(input_tensor)
                step_logits = (token_logits[0, -1, :] / temperature).clone()
                if blocked_indices:
                    step_logits[blocked_indices] = -float("inf")
                next_probabilities = torch.softmax(step_logits, dim=-1)
                next_token_index = int(torch.multinomial(next_probabilities, 1).item())
                if next_token_index == end_token_index:
                    break
                current_tokens.append(next_token_index)
            generated_names.append(decode_token_indices(current_tokens, index_to_token))
    finally:
        model.train(was_training)
    return generated_names
