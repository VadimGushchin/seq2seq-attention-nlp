# Project Map: `seq2seq-attention-nlp`

**Дата актуализации:** 2026-12-15 | **Статус:** актуально, все модули `src/`, ноутбуки `notebooks/` и графики `assets/` собраны, выполнены и проверены.

## Дерево директорий

```text
seq2seq-attention-nlp/
├── README.md
├── project-map.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── vanishing_gradients.png
│   └── multihead_attention_heatmap.png
├── src/
│   ├── __init__.py
│   ├── vocab_and_dataset.py
│   ├── rnn_models.py
│   ├── attention_nmt.py
│   └── diagnostics_and_metrics.py
└── notebooks/
    ├── 01_rnn_and_multitask_lm.ipynb
    └── 02_seq2seq_and_multihead_attention.ipynb
```

## Карта модулей (`src/`)

| Путь к файлу | Назначение (1 строка) | Ключевые публичные классы / функции | Основные зависимости |
| :--- | :--- | :--- | :--- |
| `src/__init__.py` | Пакетный фасад и публичные реэкспорты всех модулей (83 символа) | `__all__` (модели RNN/Attention/Transformer, пайплайны данных, метрики, хуки и колбэки) | `src.*` |
| `src/vocab_and_dataset.py` | Символьная токенизация без утечек, сплиты 80/10/10, датасеты PyTorch и батчирование с паддингом | `SPECIAL_TOKENS`, `NON_CONTENT_TOKENS`, `GENDER_MAPPING`, `build_vocabulary`, `encode_name`, `decode_token_indices`, `decode_name`, `prepare_gender_names_splits`, `NamesDataset`, `DataPipeline`, `SequenceDataset`, `create_padded_collate` | `numpy`, `pandas`, `scikit-learn`, `torch` |
| `src/rnn_models.py` | Ячейки Vanilla RNN, GRU, LSTM с нуля, обёртки PyTorch `nn.RNN/GRU/LSTM`, циклы single/multi-task обучения и температурная генерация | `RecurrentState`, `BaseMultitaskRNN`, `MultiTaskSequenceModel`, `VanillaRNN`, `CustomGRU`, `CustomLSTM`, `BuiltinMultitaskRNN`, `process_epoch`, `train_model`, `process_multitask_epoch`, `train_multitask`, `generate_names` | `torch`, `src.vocab_and_dataset` |
| `src/attention_nmt.py` | Seq2Seq Encoder-Decoder, `ScaledDotProductAttention`, `MultiHeadAttention` (`n_heads=3`), `PositionalEncoding` (sin/cos и обучаемый), `TransformerSeq2Seq` с causal mask и цикл обучения NMT | `validate_positive_dimension`, `resolve_attention_dimension`, `scaled_dot_product_attention`, `split_attention_heads`, `merge_attention_heads`, `PositionalEncoding`, `RNNEncoderLM`, `generate_encoder_names`, `RNNDecoder`, `AttentionDecoder`, `MultiHeadAttentionDecoder`, `Seq2Seq`, `AttentionSeq2Seq`, `build_padding_mask`, `build_causal_mask`, `combine_target_masks`, `TokenPositionalEmbedding`, `MultiHeadTransformerAttention`, `PositionwiseFeedForward`, `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerEncoder`, `TransformerDecoder`, `TransformerSeq2Seq`, `get_transformer_cross_attention_matrices`, `EarlyStopping`, `SampleTranslationCallback`, `create_sample_callback`, `MultiHeadAttentionPlotCallback`, `evaluate_perplexity`, `train_seq2seq_model` | `numpy`, `torch`, `src.vocab_and_dataset`, `src.diagnostics_and_metrics` |
| `src/diagnostics_and_metrics.py` | Perplexity (CE и ручной), ROC-AUC, символьный n-gram BLEU, backward hooks (норма Фробениуса), извлечение эмбеддингов/фич и матриц внимания | `VOWELS`, `SOFT_ENDINGS`, `CONSONANT_ENDINGS`, `calculate_perplexity_from_loss`, `calculate_perplexity_manual`, `negative_log_likelihood_gender_loss`, `evaluate_roc_auc`, `extract_name_embeddings`, `extract_morphological_features`, `collect_embedding_gradients`, `compute_mean_frobenius_norms`, `get_attention_alignment_matrix`, `get_multihead_attention_alignment_matrices`, `extract_character_ngrams`, `build_ngram_vocabulary`, `vectorize_names_to_ngrams`, `compute_corpus_ngram_bleu`, `evaluate_model_ngram_bleu` | `numpy`, `scikit-learn`, `torch`, `src.vocab_and_dataset` |

## Карта экспериментов (`notebooks/`)

| Ноутбук | Назначение | Используемые модули `src/` | Выходные артефакты |
| :--- | :--- | :--- | :--- |
| `notebooks/01_rnn_and_multitask_lm.ipynb` | EDA корпуса имён, обучение `VanillaRNN`/`CustomGRU`/`CustomLSTM` (LM, Gender, Multitask), сравнение Perplexity, диагностика затухающих градиентов, PCA/t-SNE эмбеддингов, сравнение с `BuiltinMultitaskRNN` и `HistGradientBoostingClassifier` | `src.vocab_and_dataset`, `src.rnn_models`, `src.diagnostics_and_metrics` | `assets/vanishing_gradients.png` |
| `notebooks/02_seq2seq_and_multihead_attention.ipynb` | Предобучение `RNNEncoderLM`, сравнение `Seq2Seq`, `AttentionSeq2Seq`, `Sinusoidal PE` vs `Trainable PE`, `MultiHeadAttentionDecoder` (`n_heads=3`) и `TransformerSeq2Seq` (`4 heads, 2 layers`) по Perplexity и 4-gram BLEU | `src.vocab_and_dataset`, `src.attention_nmt`, `src.diagnostics_and_metrics` | `assets/multihead_attention_heatmap.png` |

## Точки расширения

- **REST API (`app.py`):** обёртывание `AttentionSeq2Seq + Sinusoidal PE` (транслитерация `Latin -> Cyrillic`) и `BuiltinMultitaskRNN` (генерация имён + скоринг пола) в FastAPI + Pydantic (`POST /transliterate`, `POST /generate`).
- **Контейнеризация и тесты:** `Dockerfile` (`python:3.10-slim` с CPU-сборкой PyTorch) и `tests/test_seq2seq.py` (`pytest`) поверх фасада `src/__init__.py`.