# Sequence-to-Sequence, Multi-Head Attention & Transformer for NLP

Модульный проект по символьному моделированию языка, бинарной классификации и транслитерации имён (`Latin -> Cyrillic`) на корпусе *Baby Names* (PyTorch). В репозитории собраны ручные реализации рекуррентных ячеек (`Vanilla RNN`, `GRU`, `LSTM`), многозадачное обучение (*hard parameter sharing*), механизм внимания (`Scaled Dot-Product` и `Multi-Head Attention`), позиционное кодирование (`Sinusoidal` и `Trainable PE`) и архитектура `TransformerSeq2Seq`.

## Постановка задачи и контроль утечек

1. **Языковое моделирование и классификация пола (`01_rnn_and_multitask_lm.ipynb`):**
   - Корпус из **6,782** имён длиной от 2 до 11 символов (мода — 6 символов; баланс классов: `boy` — 3,437 / `50.68%`, `girl` — 3,345 / `49.32%`).
   - Стратифицированное разбиение **80 / 10 / 10** (`5,425` train / `678` valid / `679` test). Символьный словарь (30 токенов с `<PAD>`, `<SOS>`, `<EOS>`, `<UNK>`) и максимальная длина последовательности фиксируются строго по `train`, редкие символы на `valid`/`test` маппятся в `<UNK>`.
2. **Символьный машинный перевод `Latin -> Cyrillic` (`02_seq2seq_and_multihead_attention.ipynb`):**
   - Параллельный корпус разделён в пропорции **80 / 10 / 10** (`5,424` train / `678` valid / `678` test). Словари строятся независимо на обучающей выборке (`56` токенов для латиницы и `70` для кириллицы).

---

## Результаты экспериментов

### 1. Языковое моделирование и классификация пола (Baby Names)

Perplexity вычисляется по кросс-энтропии предсказания следующего символа ($PP = \exp(\text{Loss}_{CE})$); для равномерного случайного угадывания по словарю из 30 токенов $PP = 30.0000$.

| Модель | Режим обучения | Valid Perplexity | Test ROC-AUC | Время на CPU (20 эп.) |
| :--- | :--- | :---: | :---: | :---: |
| Random Model (Uniform) | Baseline | 30.0000 | — | — |
| Most Popular Letters Baseline | Unigram frequency | 16.9038 | — | — |
| Vanilla RNN (с нуля) | Single-task LM | 7.2994 | 0.5406 | — |
| Custom GRU (с нуля) | Single-task LM | 7.0291 | 0.6065 | — |
| Custom LSTM (с нуля) | Single-task LM | **7.0104** | 0.5327 | — |
| Vanilla RNN (с нуля) | Single-task Gender (`BCELoss`) | — | 0.9125 | — |
| Custom GRU (с нуля) | Single-task Gender (`BCELoss`) | — | 0.9007 | — |
| Custom LSTM (с нуля) | Single-task Gender (`BCELoss`) | — | 0.9135 | — |
| Multitask Vanilla RNN | Joint LM + Gender | 7.6993 | **0.9204** | — |
| Multitask Custom GRU | Joint LM + Gender | 7.2911 | 0.8854 | — |
| Multitask Custom LSTM | Joint LM + Gender | 7.3509 | 0.9110 | — |
| Built-in `nn.RNN` (`<EOS>` pooling) | Joint LM + Gender (`AdamW`) | 7.8383 | 0.9194 | 28.73 с |
| Built-in `nn.GRU` (`<EOS>` pooling) | Joint LM + Gender (`AdamW`) | 7.3787 | 0.9174 | 43.86 с |
| Built-in `nn.LSTM` (`<EOS>` pooling) | Joint LM + Gender (`AdamW`) | 7.3195 | 0.9199 | 72.60 с |
| `HistGradientBoostingClassifier` | Tabular baseline (610 TF-IDF + morph фич) | — | 0.9162 | 14.53 с |

*Примечание:* для однозадачных классификаторов пола и табличного `HistGradientBoostingClassifier` языковая перплексия не определена, так как у них нет головы предсказания следующего символа.

### 2. Транслитерация и машинный перевод (`Latin -> Cyrillic`)

Модели обучались с `EarlyStopping` (`patience = 5`, `batch_size = 128`, `Adam lr = 1e-3`, `emb_dim = 64`, `hid_dim = 128`). Качество оценивалось по **Test Perplexity** и корпусному символьному **4-gram BLEU** со сглаживанием.

| Модель | Best Valid Loss | Test Perplexity | Test Char BLEU |
| :--- | :---: | :---: | :---: |
| RNN Seq2Seq (Baseline, без внимания) | 1.2709 | 3.4245 | 0.2087 |
| RNN Seq2Seq + Sinusoidal PE | 1.2093 | 3.2886 | 0.2373 |
| RNN Seq2Seq + Trainable PE | 1.1639 | 3.1886 | 0.2357 |
| Attention Seq2Seq (Scaled Dot-Product) | 0.4031 | 1.4423 | 0.7356 |
| **Attention Seq2Seq + Sinusoidal PE** | 0.3915 | **1.3967** | **0.7644** |
| Attention Seq2Seq + Trainable PE | 0.3975 | 1.4081 | 0.7643 |
| Multi-Head Attention Seq2Seq (3 heads) | **0.3871** | 1.4403 | 0.7335 |
| Transformer Seq2Seq (4 heads, 2 layers) | 0.6162 | 1.7498 | 0.6190 |

**Выводы по экспериментам:**
- Добавление механизма внимания снимает проблему сжатия входной последовательности в один вектор: `Test Char BLEU` вырастает с **0.2087** до **0.7356**, а перплексия падает с **3.4245** до **1.4423**.
- Явное позиционное кодирование (`Sinusoidal PE` и `Trainable PE`) улучшает оба семейства моделей; лучший баланс на тесте показывает `Attention Seq2Seq + Sinusoidal PE` (**BLEU = 0.7644**, **Perplexity = 1.3967**).
- Полный `TransformerSeq2Seq` без предобученного энкодера на корпусе из 5,424 коротких пар уступает гибриду `GRU Encoder + Attention Decoder` (`BLEU = 0.6190`), которому помогает индуктивное смещение рекуррентного слоя.

---

## Диагностика и визуализация

### Затухание градиентов (`Vanishing Gradients`)

Через `register_full_backward_hook` на слое эмбеддингов собраны 4D-тензоры градиентов `(epochs, seq_len, vocab_size, emb_dim)` и посчитаны средние нормы Фробениуса по позициям токенов. В задаче *many-to-one* (`Gender Classification`, ошибка только на `<EOS>`) норма градиента у `Vanilla RNN` экспоненциально падает к началу слова, тогда как `Custom GRU` и `Custom LSTM` удерживают сигнал до первых символов. В *many-to-many* (`Language Modeling`) локальный сигнал на каждом шаге выравнивает нормы всех трёх архитектур.

![Gradient Frobenius Norms](assets/vanishing_gradients.png)

### Выравнивание голов внимания (`Multi-Head Attention`)

Тепловая карта весов трёх голов внимания на проверочном имени `gonzalo` показывает распределение фокуса между соседними позициями латинского входа при пошаговой генерации кириллических символов:

![Multi-Head Attention Heatmap](assets/multihead_attention_heatmap.png)

---

## Структура репозитория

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
│   ├── __init__.py                 # Фасад пакета (83 публичных экспорта)
│   ├── vocab_and_dataset.py        # Словари без утечек, сплиты 80/10/10, NamesDataset, DataPipeline, SequenceDataset
│   ├── rnn_models.py               # VanillaRNN, CustomGRU, CustomLSTM, BuiltinMultitaskRNN, циклы обучения, генерация
│   ├── attention_nmt.py            # ScaledDotProduct/MultiHeadAttention, PositionalEncoding, Seq2Seq, TransformerSeq2Seq
│   └── diagnostics_and_metrics.py  # Perplexity, ROC-AUC, n-gram BLEU, backward hooks (Фробениус), матрицы внимания
└── notebooks/
    ├── 01_rnn_and_multitask_lm.ipynb
    └── 02_seq2seq_and_multihead_attention.ipynb
```

---

## Быстрый старт

1. Клонируйте репозиторий и установите зависимости:
   ```bash
   git clone https://github.com/VadimGushchin/seq2seq-attention-nlp.git
   cd seq2seq-attention-nlp
   pip install -r requirements.txt
   ```
2. Поместите датасеты *Baby Names* в директорию `data/`:
   - `data/babynames-clean.csv` (формат `name,gender` без заголовка — для ноутбука `01`);
   - `data/baby_names.csv` (формат `latin;cyrillic` с разделителем `;` — для ноутбука `02`).
3. Запустите ноутбуки в `notebooks/` последовательно или импортируйте компоненты напрямую из `src`:
   ```python
   from src import (
       AttentionDecoder,
       AttentionSeq2Seq,
       CustomGRU,
       CustomLSTM,
       MultiHeadAttentionDecoder,
       PositionalEncoding,
       RNNEncoderLM,
       TransformerSeq2Seq,
       VanillaRNN,
       compute_corpus_ngram_bleu,
   )
   ```