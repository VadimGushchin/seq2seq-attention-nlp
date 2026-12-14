"""Токенизация, словари без утечек, стратифицированные сплиты 80/10/10 и датасеты PyTorch."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import Dataset

SPECIAL_TOKENS = ("<PAD>", "<SOS>", "<EOS>", "<UNK>")
PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN = SPECIAL_TOKENS
NON_CONTENT_TOKENS = frozenset((PAD_TOKEN, SOS_TOKEN, EOS_TOKEN))

GENDER_MAPPING: dict[str, int] = {
    "m": 0,
    "male": 0,
    "boy": 0,
    "0": 0,
    "0.0": 0,
    "f": 1,
    "female": 1,
    "girl": 1,
    "1": 1,
    "1.0": 1,
}


def build_vocabulary(texts: Sequence[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Строит символьные словари token_to_index и index_to_token строго по переданной выборке.
    Вход: последовательность строк texts (только train). Выход: (token_to_index, index_to_token).
    """
    vocabulary_tokens = [*SPECIAL_TOKENS, *sorted(set("".join(texts)))]
    token_to_index = {token: index for index, token in enumerate(vocabulary_tokens)}
    index_to_token = dict(enumerate(vocabulary_tokens))
    return token_to_index, index_to_token


def encode_name(
    name: str,
    token_to_index: dict[str, int],
    padded_length: int | None = None,
    padding_token: str = PAD_TOKEN,
    truncate: bool = False,
) -> list[int]:
    """Кодирует строку в индексы со спецтокенами, fallback на <UNK> и опциональным паддингом.
    Вход: name, token_to_index, padded_length, padding_token, truncate. Выход: список индексов.
    """
    unknown_index = token_to_index[UNK_TOKEN]
    content_characters = name
    if padded_length is not None:
        max_content_length = padded_length - 2
        if max_content_length < 0:
            raise ValueError(
                f"padded_length must be >= 2 to hold SOS/EOS, got {padded_length}."
            )
        if len(content_characters) > max_content_length:
            if not truncate:
                raise ValueError(
                    f"Sequence length ({len(content_characters) + 2}) exceeds padded_length ({padded_length})."
                )
            content_characters = content_characters[:max_content_length]
    encoded_tokens = [
        token_to_index[SOS_TOKEN],
        *(
            token_to_index.get(character, unknown_index)
            for character in content_characters
        ),
        token_to_index[EOS_TOKEN],
    ]
    if padded_length is not None:
        encoded_tokens.extend(
            [token_to_index[padding_token]] * (padded_length - len(encoded_tokens))
        )
    return encoded_tokens


def decode_token_indices(
    token_indices: Sequence[int] | np.ndarray,
    index_to_token: dict[int, str],
    ignored_tokens: frozenset[str] = NON_CONTENT_TOKENS,
) -> str:
    """Декодирует последовательность индексов в строку без служебных токенов.
    Вход: token_indices, index_to_token, ignored_tokens. Выход: очищенная строка.
    """
    return "".join(
        token
        for token_index in token_indices
        if (token := index_to_token.get(int(token_index), "")) not in ignored_tokens
    )


decode_name = decode_token_indices


def prepare_gender_names_splits(
    dataset_path: str | Path,
    random_state: int = 42,
    holdout_fraction: float = 0.2,
    test_fraction_of_holdout: float = 0.5,
) -> dict[str, Any]:
    """Загружает Baby Names (name, gender), делит 80/10/10 со стратификацией и строит словарь/длину строго на train.
    Вход: путь dataset_path, random_state, доли разбиения. Выход: словарь со словарями, сплитами и max_sequence_length.
    """
    names_frame = (
        pd.read_csv(dataset_path, header=None, names=["name", "gender"]).dropna().copy()
    )
    names_frame["name"] = names_frame["name"].astype(str).str.strip().str.lower()
    names_frame["gender"] = names_frame["gender"].astype(str).str.strip().str.lower()
    unmapped_genders = names_frame[~names_frame["gender"].isin(GENDER_MAPPING)][
        "gender"
    ].unique()
    if len(unmapped_genders) > 0:
        raise ValueError(f"Unknown gender labels: {unmapped_genders.tolist()}")
    names_frame["gender"] = names_frame["gender"].map(GENDER_MAPPING).astype(int)

    all_names = names_frame["name"].tolist()
    all_targets = names_frame["gender"].to_numpy()
    train_names, holdout_names, train_targets, holdout_targets = train_test_split(
        all_names,
        all_targets,
        test_size=holdout_fraction,
        random_state=random_state,
        stratify=all_targets,
    )
    valid_names, test_names, valid_targets, test_targets = train_test_split(
        holdout_names,
        holdout_targets,
        test_size=test_fraction_of_holdout,
        random_state=random_state,
        stratify=holdout_targets,
    )
    token_to_index, index_to_token = build_vocabulary(train_names)
    max_sequence_length = max(len(name) for name in train_names) + 2

    def _encode_split(split_names: Sequence[str], allow_truncate: bool) -> np.ndarray:
        """Кодирует сплит имён в 2D-массив индексов фиксированной длины.
        Вход: split_names, флаг allow_truncate. Выход: np.ndarray int64 формы (N, max_sequence_length).
        """
        return np.array(
            [
                encode_name(
                    name,
                    token_to_index,
                    padded_length=max_sequence_length,
                    truncate=allow_truncate,
                )
                for name in split_names
            ],
            dtype=np.int64,
        )

    return {
        "token_to_index": token_to_index,
        "index_to_token": index_to_token,
        "max_sequence_length": max_sequence_length,
        "splits": {
            "train": (_encode_split(train_names, False), train_targets, train_names),
            "valid": (_encode_split(valid_names, True), valid_targets, valid_names),
            "test": (_encode_split(test_names, True), test_targets, test_names),
        },
    }


class NamesDataset(Dataset):
    """Датасет закодированных имён и бинарных меток пола для PyTorch DataLoader."""

    def __init__(
        self, encoded_sequences: np.ndarray, gender_targets: np.ndarray
    ) -> None:
        """Сохраняет тензоры последовательностей и бинарных меток пола.
        Вход: encoded_sequences (N, T), gender_targets (N,). Выход: None.
        """
        self.sequences = torch.tensor(encoded_sequences, dtype=torch.long)
        self.targets = torch.tensor(gender_targets, dtype=torch.float32)

    def __len__(self) -> int:
        """Возвращает число примеров в датасете."""
        return len(self.sequences)

    def __getitem__(self, sample_index: int) -> tuple[Tensor, Tensor]:
        """Возвращает пару (тензор токенов имени, метка пола) по индексу."""
        return self.sequences[sample_index], self.targets[sample_index]


@dataclass
class DataPipeline:
    """Пайплайн подготовки параллельного корпуса имён (latin -> cyrillic) со сплитом 80/10/10."""

    dataset_path: str | Path = "data/baby_names.csv"
    random_seed: int = 42
    holdout_fraction: float = 0.2
    test_fraction_of_holdout: float = 0.5

    def _split_parallel_corpus(
        self, source_texts: Sequence[str], target_texts: Sequence[str]
    ) -> tuple[list[str], ...]:
        """Разбивает параллельный корпус на train, valid и test с фиксированным seed.
        Вход: source_texts, target_texts. Выход: 6 списков (source/target для train, valid, test).
        """
        source_train, source_holdout, target_train, target_holdout = train_test_split(
            list(source_texts),
            list(target_texts),
            test_size=self.holdout_fraction,
            random_state=self.random_seed,
        )
        source_valid, source_test, target_valid, target_test = train_test_split(
            source_holdout,
            target_holdout,
            test_size=self.test_fraction_of_holdout,
            random_state=self.random_seed,
        )
        return (
            source_train,
            source_valid,
            source_test,
            target_train,
            target_valid,
            target_test,
        )

    def prepare(self) -> dict[str, Any]:
        """Читает параллельный CSV, строит словари строго на train и кодирует все 3 сплита.
        Вход: нет (использует поля dataclass). Выход: словарь {'vocabs': ..., 'datasets': ...}.
        """
        corpus_frame = (
            pd.read_csv(self.dataset_path, sep=";").dropna().drop_duplicates()
        )
        splits = self._split_parallel_corpus(
            corpus_frame["latin"].astype(str).tolist(),
            corpus_frame["cyrillic"].astype(str).tolist(),
        )
        english_vocab = build_vocabulary(splits[0])
        russian_vocab = build_vocabulary(splits[3])
        return {
            "vocabs": {"eng": english_vocab, "rus": russian_vocab},
            "datasets": {
                split_name: (
                    [encode_name(text, english_vocab[0]) for text in english_texts],
                    [encode_name(text, russian_vocab[0]) for text in russian_texts],
                )
                for split_name, english_texts, russian_texts in zip(
                    ("train", "valid", "test"), splits[:3], splits[3:]
                )
            },
        }


class SequenceDataset(Dataset):
    """Датасет последовательностей для языкового моделирования (LM) или Seq2Seq-перевода."""

    def __init__(
        self,
        source_sequences: Sequence[Sequence[int]],
        target_sequences: Sequence[Sequence[int]] | None = None,
    ) -> None:
        """Инициализирует тензоры исходных и опциональных целевых последовательностей.
        Вход: source_sequences, target_sequences (или None для LM). Выход: None.
        """
        if target_sequences is not None and len(source_sequences) != len(
            target_sequences
        ):
            raise ValueError(
                "source_sequences and target_sequences must have equal length."
            )
        self.source_tensors = [
            torch.tensor(sequence, dtype=torch.long) for sequence in source_sequences
        ]
        self.target_tensors = (
            [torch.tensor(sequence, dtype=torch.long) for sequence in target_sequences]
            if target_sequences is not None
            else None
        )

    def __len__(self) -> int:
        """Возвращает число последовательностей в датасете."""
        return len(self.source_tensors)

    def __getitem__(self, sample_index: int) -> tuple[Tensor, ...]:
        """Возвращает (input, target) для LM или (source, target_input, target_output) для Seq2Seq."""
        source_tensor = self.source_tensors[sample_index]
        if self.target_tensors is None:
            return source_tensor[:-1], source_tensor[1:]
        target_tensor = self.target_tensors[sample_index]
        return source_tensor, target_tensor[:-1], target_tensor[1:]


def create_padded_collate(
    padding_indices: int | Sequence[int],
) -> Callable[[list[tuple[Tensor, ...]]], tuple[Tensor, ...]]:
    """Создаёт функцию collate_fn с динамическим паддингом батча до максимальной длины.
    Вход: padding_indices (int или последовательность по столбцам батча). Выход: функция collate.
    """

    def collate_batch(batch: list[tuple[Tensor, ...]]) -> tuple[Tensor, ...]:
        """Выравнивает тензоры каждого столбца батча паддингом.
        Вход: список кортежей тензоров batch. Выход: кортеж выровненных тензоров (B, T_max).
        """
        batch_columns = list(zip(*batch))
        padding_values = (
            [padding_indices] * len(batch_columns)
            if isinstance(padding_indices, int)
            else list(padding_indices)
        )
        if len(padding_values) != len(batch_columns):
            raise ValueError(
                f"padding_indices ({len(padding_values)}) != batch columns ({len(batch_columns)})."
            )
        return tuple(
            nn.utils.rnn.pad_sequence(
                list(column_tensors), batch_first=True, padding_value=padding_value
            )
            for column_tensors, padding_value in zip(batch_columns, padding_values)
        )

    return collate_batch
