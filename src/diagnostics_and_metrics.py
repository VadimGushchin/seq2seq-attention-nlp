"""Метрики (Perplexity, ROC AUC, n-gram BLEU), диагностика градиентов через хуки и анализ внимания."""

import math
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.utils.data import DataLoader

from src.vocab_and_dataset import decode_token_indices

VOWELS = frozenset("aeiouy")
SOFT_ENDINGS = frozenset({"e", "i", "y"})
CONSONANT_ENDINGS = frozenset({"n", "r", "l", "s", "d", "t"})
DEFAULT_MAXIMUM_TRANSLATION_LENGTH = 50
DEFAULT_MAX_NGRAM_ORDER = 4
DEFAULT_SMOOTHING_EPSILON = 0.1


def calculate_perplexity_from_loss(cross_entropy_loss: float) -> float:
    """Вычисляет Perplexity из скалярного Cross-Entropy Loss с защитой от переполнения.
    Вход: cross_entropy_loss. Выход: значение перплексии float.
    """
    try:
        return math.exp(cross_entropy_loss)
    except OverflowError:
        return float("inf")


@torch.no_grad()
def calculate_perplexity_manual(
    model: nn.Module, data_loader: DataLoader, padding_index: int, device: torch.device
) -> float:
    """Вычисляет Perplexity напрямую по softmax-вероятностям истинных не-паддинг токенов.
    Вход: модель, data_loader, padding_index, device. Выход: значение перплексии float.
    """
    was_training = model.training
    model.eval()
    total_negative_log_likelihood, total_tokens = 0.0, 0.0
    try:
        for token_batch, _ in data_loader:
            token_batch = token_batch.to(device)
            token_logits, _ = model(token_batch[:, :-1])
            target_tokens = token_batch[:, 1:]
            probabilities = F.softmax(token_logits, dim=-1)
            target_probabilities = probabilities.gather(
                dim=-1, index=target_tokens.unsqueeze(-1)
            ).squeeze(-1)
            valid_mask = (target_tokens != padding_index).float()
            total_negative_log_likelihood += (
                (-torch.log(target_probabilities.clamp(min=1e-10)) * valid_mask)
                .sum()
                .item()
            )
            total_tokens += valid_mask.sum().item()
    finally:
        model.train(was_training)
    return (
        calculate_perplexity_from_loss(total_negative_log_likelihood / total_tokens)
        if total_tokens > 0
        else float("inf")
    )


def negative_log_likelihood_gender_loss(
    gender_probabilities: Tensor, gender_targets: Tensor
) -> Tensor:
    """Вычисляет NLLLoss поверх вероятностей Sigmoid через двухклассовое распределение [1 - p, p].
    Вход: gender_probabilities (B, 1), gender_targets (B, 1). Выход: скалярный тензор ошибки.
    """
    two_class_probabilities = torch.cat(
        (1.0 - gender_probabilities, gender_probabilities), dim=1
    )
    return F.nll_loss(
        torch.log(two_class_probabilities.clamp(min=1e-10)),
        gender_targets.reshape(-1).long(),
    )


@torch.no_grad()
def evaluate_roc_auc(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    verbose: bool = True,
) -> float:
    """Вычисляет ROC AUC для бинарной классификации пола на переданном DataLoader.
    Вход: модель, data_loader, device, флаг verbose. Выход: значение ROC AUC float.
    """
    was_training = model.training
    model.eval()
    predicted_probabilities, true_targets = [], []
    try:
        for token_batch, target_batch in data_loader:
            _, gender_probabilities = model(token_batch.to(device))
            predicted_probabilities.extend(
                gender_probabilities.detach().cpu().reshape(-1).tolist()
            )
            true_targets.extend(target_batch.tolist())
    finally:
        model.train(was_training)
    roc_auc = float(roc_auc_score(true_targets, predicted_probabilities))
    if verbose:
        print(f"Test Gender ROC AUC: {roc_auc:.4f}")
    return roc_auc


@torch.no_grad()
def extract_name_embeddings(
    model: nn.Module,
    data_loader: DataLoader,
    padding_index: int,
    index_to_token: dict[int, str],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Извлекает скрытые векторы целых имён на позиции последнего не-паддинг токена (<EOS>).
    Вход: модель с encode_sequence, data_loader, padding_index, index_to_token, device. Выход: ((N, H), (N,), имена).
    """
    was_training = model.training
    model.eval()
    embedding_batches, target_batches, decoded_names = [], [], []
    try:
        for token_batch, target_batch in data_loader:
            token_batch = token_batch.to(device)
            last_token_positions = (token_batch != padding_index).long().sum(
                dim=1
            ).clamp(min=1) - 1
            batch_indices = torch.arange(token_batch.size(0), device=device)
            hidden_sequence = model.encode_sequence(token_batch)
            embedding_batches.append(
                hidden_sequence[batch_indices, last_token_positions].cpu().numpy()
            )
            target_batches.append(target_batch.numpy())
            decoded_names.extend(
                decode_token_indices(sequence, index_to_token)
                for sequence in token_batch.cpu().tolist()
            )
    finally:
        model.train(was_training)
    return np.vstack(embedding_batches), np.concatenate(target_batches), decoded_names


def extract_morphological_features(names: Sequence[str]) -> np.ndarray:
    """Извлекает 10 морфологических и фонетических признаков из последовательности имён.
    Вход: последовательность строк names. Выход: матрица float32 формы (N, 10).
    """
    features = []
    for name in names:
        normalized_name = name.strip().lower()
        if not normalized_name:
            features.append([0, 0, 0.0, 0, 0, 0, 0, -1, -1, -1])
            continue
        name_length = len(normalized_name)
        vowel_count = sum(character in VOWELS for character in normalized_name)
        last_character = normalized_name[-1]
        features.append(
            [
                name_length,
                vowel_count,
                vowel_count / name_length,
                int(last_character in VOWELS),
                int(last_character == "a"),
                int(last_character in SOFT_ENDINGS),
                int(last_character in CONSONANT_ENDINGS),
                ord(normalized_name[0]) - ord("a"),
                ord(last_character) - ord("a"),
                ord(normalized_name[-2]) - ord("a") if name_length >= 2 else -1,
            ]
        )
    return np.array(features, dtype=np.float32)


def _accumulate_batch_gradients(
    model: nn.Module,
    token_batch: Tensor,
    target_batch: Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    captured_gradients: list[Tensor],
    epoch_gradients: Tensor,
    task_name: str,
    device: torch.device,
) -> None:
    """Выполняет шаг обучения на батче и суммирует градиенты эмбеддингов по позициям.
    Вход: модель, батчи, оптимизатор, критерий, буфер хука, аккумулятор, task_name, device. Выход: None.
    """
    token_batch = token_batch.to(device)
    optimizer.zero_grad()
    captured_gradients.clear()
    if task_name == "gender":
        input_tokens = token_batch
        _, gender_probabilities = model(input_tokens)
        loss = criterion(
            gender_probabilities, target_batch.to(device).unsqueeze(1).float()
        )
    else:
        input_tokens = token_batch[:, :-1]
        token_logits, _ = model(input_tokens)
        loss = criterion(token_logits.transpose(1, 2), token_batch[:, 1:])
    loss.backward()
    optimizer.step()
    batch_gradients = captured_gradients[0]
    tokens_on_cpu = input_tokens.detach().cpu()
    for position_index in range(epoch_gradients.size(0)):
        epoch_gradients[position_index].index_add_(
            0, tokens_on_cpu[:, position_index], batch_gradients[:, position_index, :]
        )


def collect_embedding_gradients(
    model: nn.Module,
    data_loader: DataLoader,
    epochs: int,
    vocabulary_size: int,
    embedding_dimension: int,
    device: torch.device,
    task_name: str = "gender",
    padding_index: int = 0,
    learning_rate: float = 1e-3,
) -> Tensor:
    """Собирает градиенты слоя model.embedding через backward-хук в 4D-тензор (E, T, V, D).
    Вход: модель, data_loader, epochs, размеры словаря/эмбеддинга, device, task_name. Выход: тензор (E, T, V, D).
    """
    if task_name not in {"gender", "language_modeling"}:
        raise ValueError(
            f"Unsupported task_name: {task_name!r}. Expected 'gender' or 'language_modeling'."
        )
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = (
        nn.BCELoss()
        if task_name == "gender"
        else nn.CrossEntropyLoss(ignore_index=padding_index)
    )
    sample_tokens, _ = next(iter(data_loader))
    sequence_length = (
        sample_tokens.size(1) if task_name == "gender" else sample_tokens.size(1) - 1
    )

    captured_gradients: list[Tensor] = []
    hook_handle = model.embedding.register_full_backward_hook(
        lambda _module, _grad_input, grad_output: captured_gradients.append(
            grad_output[0].detach().cpu()
        )
    )
    all_epochs_gradients = torch.zeros(
        epochs, sequence_length, vocabulary_size, embedding_dimension
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for epoch_index in range(epochs):
                model.train()
                epoch_gradients = torch.zeros(
                    sequence_length, vocabulary_size, embedding_dimension
                )
                for token_batch, target_batch in data_loader:
                    _accumulate_batch_gradients(
                        model,
                        token_batch,
                        target_batch,
                        optimizer,
                        criterion,
                        captured_gradients,
                        epoch_gradients,
                        task_name,
                        device,
                    )
                all_epochs_gradients[epoch_index] = epoch_gradients / len(
                    data_loader.dataset
                )
    finally:
        hook_handle.remove()
    return all_epochs_gradients


def compute_mean_frobenius_norms(gradients_tensor: Tensor) -> Tensor:
    """Вычисляет средние по эпохам нормы Фробениуса градиентов для каждой позиции токена.
    Вход: 4D-тензор градиентов (E, T, V, D). Выход: 1D-тензор средних норм (T,).
    """
    return torch.linalg.norm(gradients_tensor, ord="fro", dim=(-2, -1)).mean(dim=0)


def _extract_alignment(
    model: nn.Module,
    source_tokens: Tensor,
    start_token_index: int,
    end_token_index: int,
    maximum_sequence_length: int,
    multihead: bool,
) -> tuple[list[int], np.ndarray]:
    """Запускает авторегрессионное декодирование со сбором матриц весов внимания по шагам.
    Вход: модель с run_inference_decoding, source_tokens (L,) или (1, L), границы, multihead. Выход: (preds, weights).
    """
    if multihead and not hasattr(model.decoder, "num_heads"):
        raise TypeError(
            f"Expected multi-head decoder with 'num_heads', got {type(model.decoder).__name__}."
        )
    if maximum_sequence_length < 0:
        raise ValueError(
            f"maximum_sequence_length must be >= 0, got {maximum_sequence_length}."
        )
    batched_source = (
        source_tokens.unsqueeze(0) if source_tokens.ndim == 1 else source_tokens
    )
    if batched_source.ndim != 2 or batched_source.size(0) != 1:
        raise ValueError(
            f"Expected 1D or (1, L) source_tokens, got {tuple(source_tokens.shape)}."
        )
    predicted_indices, attention_steps = model.run_inference_decoding(
        batched_source,
        start_token_index,
        end_token_index,
        maximum_sequence_length,
        collect_attention=True,
    )
    if not attention_steps:
        empty_shape = (
            (model.decoder.num_heads, batched_source.size(1), 0)
            if multihead
            else (batched_source.size(1), 0)
        )
        return predicted_indices, np.zeros(empty_shape, dtype=np.float32)
    stacked_weights = (
        np.stack(
            [step_tensor[0, :, 0, :].numpy() for step_tensor in attention_steps], axis=2
        )
        if multihead
        else np.stack(
            [step_tensor[0, 0, :].numpy() for step_tensor in attention_steps], axis=1
        )
    )
    return predicted_indices, stacked_weights


def get_attention_alignment_matrix(
    model: nn.Module,
    source_tokens: Tensor,
    start_token_index: int,
    end_token_index: int,
    maximum_sequence_length: int = DEFAULT_MAXIMUM_TRANSLATION_LENGTH,
) -> tuple[list[int], np.ndarray]:
    """Извлекает 2D-матрицу выравнивания single-head attention (L_src, L_pred).
    Вход: AttentionSeq2Seq, source_tokens, индексы SOS/EOS, maximum_sequence_length. Выход: (preds, matrix).
    """
    return _extract_alignment(
        model,
        source_tokens,
        start_token_index,
        end_token_index,
        maximum_sequence_length,
        False,
    )


def get_multihead_attention_alignment_matrices(
    model: nn.Module,
    source_tokens: Tensor,
    start_token_index: int,
    end_token_index: int,
    maximum_sequence_length: int = DEFAULT_MAXIMUM_TRANSLATION_LENGTH,
) -> tuple[list[int], np.ndarray]:
    """Извлекает 3D-тензор матриц выравнивания multi-head attention (H, L_src, L_pred).
    Вход: AttentionSeq2Seq с multi-head декодером, source_tokens, индексы SOS/EOS. Выход: (preds, matrices).
    """
    return _extract_alignment(
        model,
        source_tokens,
        start_token_index,
        end_token_index,
        maximum_sequence_length,
        True,
    )


def extract_character_ngrams(text: str, ngram_order: int) -> list[str]:
    """Извлекает список символьных n-грамм заданного порядка из строки.
    Вход: строка text и порядок ngram_order >= 1. Выход: список n-грамм.
    """
    if ngram_order < 1:
        raise ValueError(f"ngram_order must be >= 1, got {ngram_order}.")
    return (
        [
            text[position : position + ngram_order]
            for position in range(len(text) - ngram_order + 1)
        ]
        if len(text) >= ngram_order
        else []
    )


def _iter_ngrams(text: str, max_ngram_order: int) -> Iterator[tuple[int, str]]:
    """Итерируется по всем символьным n-граммам порядков от 1 до max_ngram_order.
    Вход: строка text и max_ngram_order >= 1. Выход: итератор пар (порядок, n-грамма).
    """
    if max_ngram_order < 1:
        raise ValueError(f"max_ngram_order must be >= 1, got {max_ngram_order}.")
    for order in range(1, max_ngram_order + 1):
        for ngram in extract_character_ngrams(text, order):
            yield order, ngram


def build_ngram_vocabulary(
    texts: Sequence[str], max_n: int = DEFAULT_MAX_NGRAM_ORDER
) -> dict[tuple[int, str], int]:
    """Строит словарь символьных n-грамм порядков 1..max_n.
    Вход: последовательность строк texts, max_n. Выход: словарь {(порядок, n-грамма): индекс}.
    """
    max_ngram_order = max_n
    ngram_vocabulary: dict[tuple[int, str], int] = {}
    for text in texts:
        for ngram_key in _iter_ngrams(text, max_ngram_order):
            ngram_vocabulary.setdefault(ngram_key, len(ngram_vocabulary))
    return ngram_vocabulary


def vectorize_names_to_ngrams(
    texts: Sequence[str],
    ngram_vocabulary: dict[tuple[int, str], int],
    max_n: int = DEFAULT_MAX_NGRAM_ORDER,
) -> np.ndarray:
    """Преобразует список строк в матрицу частот символьных n-грамм.
    Вход: texts, ngram_vocabulary, max_n. Выход: матрица int32 формы (N, |V_ngram|).
    """
    max_ngram_order = max_n
    if max_ngram_order < 1:
        raise ValueError(f"max_n must be >= 1, got {max_ngram_order}.")
    count_matrix = np.zeros((len(texts), len(ngram_vocabulary)), dtype=np.int32)
    for row_index, text in enumerate(texts):
        for ngram_key in _iter_ngrams(text, max_ngram_order):
            if (column_index := ngram_vocabulary.get(ngram_key)) is not None:
                count_matrix[row_index, column_index] += 1
    return count_matrix


def compute_corpus_ngram_bleu(
    candidate_texts: Sequence[str],
    reference_texts: Sequence[str],
    max_n: int = DEFAULT_MAX_NGRAM_ORDER,
    smoothing_epsilon: float = DEFAULT_SMOOTHING_EPSILON,
) -> float:
    """Вычисляет корпусный символьный n-gram BLEU со сглаживанием и brevity penalty.
    Вход: candidate_texts, reference_texts, max_n, smoothing_epsilon. Выход: BLEU float в [0, 1].
    """
    max_ngram_order = max_n
    if max_ngram_order < 1 or len(candidate_texts) != len(reference_texts):
        raise ValueError("Invalid max_n or mismatched candidate/reference lengths.")
    if not candidate_texts:
        return 0.0
    clipped_counts, total_counts = [0] * max_ngram_order, [0] * max_ngram_order
    for candidate_text, reference_text in zip(candidate_texts, reference_texts):
        for order in range(1, max_ngram_order + 1):
            candidate_counter = Counter(extract_character_ngrams(candidate_text, order))
            reference_counter = Counter(extract_character_ngrams(reference_text, order))
            clipped_counts[order - 1] += sum(
                min(count, reference_counter[gram])
                for gram, count in candidate_counter.items()
            )
            total_counts[order - 1] += sum(candidate_counter.values())
    candidate_chars = sum(len(text) for text in candidate_texts)
    reference_chars = sum(len(text) for text in reference_texts)
    if candidate_chars == 0 or clipped_counts[0] == 0:
        return 0.0
    log_precision_sum = 0.0
    for order_index, (matched_count, total_count) in enumerate(
        zip(clipped_counts, total_counts)
    ):
        if matched_count == 0:
            if order_index == 0 or smoothing_epsilon <= 0.0:
                return 0.0
            precision = smoothing_epsilon / (total_count + smoothing_epsilon)
        else:
            precision = matched_count / total_count
        log_precision_sum += math.log(precision)
    brevity_penalty = (
        1.0
        if candidate_chars >= reference_chars
        else math.exp(1.0 - reference_chars / candidate_chars)
    )
    return brevity_penalty * math.exp(log_precision_sum / max_ngram_order)


def evaluate_model_ngram_bleu(
    model: nn.Module,
    dataset: Sequence[tuple[Tensor, Tensor, Tensor]],
    target_index_to_char: dict[int, str],
    start_token_index: int,
    end_token_index: int,
    device: torch.device,
    max_n: int = DEFAULT_MAX_NGRAM_ORDER,
    smoothing_epsilon: float = DEFAULT_SMOOTHING_EPSILON,
) -> tuple[float, list[str], list[str]]:
    """Оценивает модель перевода по корпусному символьному n-gram BLEU на датасете.
    Вход: модель с translate(), dataset, target_index_to_char, SOS/EOS, device, max_n. Выход: (bleu, cands, refs).
    """
    target_index_to_token = target_index_to_char
    was_training = model.training
    model.eval()
    candidates, references = [], []
    try:
        for source_tokens, _, target_tokens in dataset:
            predicted_indices = model.translate(
                source_tokens.unsqueeze(0).to(device),
                start_token_index,
                end_token_index,
            )
            candidates.append(
                decode_token_indices(predicted_indices, target_index_to_token)
            )
            references.append(
                decode_token_indices(target_tokens.tolist(), target_index_to_token)
            )
    finally:
        model.train(was_training)
    bleu_score = compute_corpus_ngram_bleu(
        candidates, references, max_n=max_n, smoothing_epsilon=smoothing_epsilon
    )
    return bleu_score, candidates, references
