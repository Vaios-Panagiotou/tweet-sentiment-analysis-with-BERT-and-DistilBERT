# Tweet Sentiment Classification

Compare two transformer models on positive and negative tweet sentiment. The notebooks walk through data preparation, model fine tuning, validation, test predictions, and visual analysis.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Start here

| If you want to… | Open |
| --- | --- |
| Train and explore BERT | [`notebooks/bert.ipynb`](notebooks/bert.ipynb) |
| Train and explore DistilBERT | [`notebooks/distilbert.ipynb`](notebooks/distilbert.ipynb) |
| Prepare the input CSVs | [Dataset format](#dataset-format) |
| Understand the outputs | [What the notebooks produce](#what-the-notebooks-produce) |

## How the project works

```mermaid
flowchart LR
    A[Train, validation, and test CSVs] --> B[Prepare and tokenize tweets]
    B --> C1[BERT fine tuning]
    B --> C2[DistilBERT fine tuning]
    C1 --> D[Validation metrics and visual analysis]
    C2 --> D
    C1 --> E[Test predictions]
    C2 --> E
```

Both models classify tweets into **negative (`0`)** or **positive (`1`)** sentiment. The notebooks use a maximum sequence length of 128 tokens.

## Choose a model

| Notebook | Base model | Classification approach | Training details |
| --- | --- | --- | --- |
| [BERT](notebooks/bert.ipynb) | `bert-base-uncased` | Dropout and a linear layer over the `[CLS]` representation | AdamW and class weighted cross entropy |
| [DistilBERT](notebooks/distilbert.ipynb) | `distilbert-base-uncased` | Hugging Face sequence classification head | AdamW, cosine restarts, and best validation checkpoint selection |

The DistilBERT workflow normalizes links, mentions, hashtags, HTML entities, contractions, and emoji before tokenization.

## Dataset format

Each notebook reads from its own data folder. Place the BERT CSVs in `data/bert/` and the DistilBERT CSVs in `data/distilbert/`:

| File | Required columns | Used for |
| --- | --- | --- |
| `train.csv` | `Text`, `Label` | Model training |
| `validation.csv` | `Text`, `Label` | Model selection and evaluation |
| `test.csv` | `ID`, `Text` | Prediction generation |

Use the same filenames and columns in each model folder. Test `ID` values are preserved in the submission. See [`data/README.md`](data/README.md) for the folder map and model-specific environment variables.

## Run a notebook

Use Python 3.10 or newer. A CUDA enabled GPU is recommended for fine tuning; a CPU can also be used. Install PyTorch using the [official selector](https://pytorch.org/get-started/locally/) if you need a specific CPU or CUDA build.

```bash
git clone https://github.com/Vaios-Panagiotou/tweet-sentiment-classifiers-bert-distilbert.git
cd tweet-sentiment-classifiers-bert-distilbert
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Launch Jupyter from the repository root:

```bash
jupyter lab notebooks/bert.ipynb
```

To use DistilBERT, open `notebooks/distilbert.ipynb` instead. Run the notebook cells in order. The first run downloads the selected pretrained weights from Hugging Face.

<details>
<summary>Using a different dataset directory</summary>

Set the environment variable for the notebook you want to run. The directory must contain `train.csv`, `validation.csv`, and `test.csv`.

```bash
# BERT
export SENTIMENT_BERT_DATA_DIR=/path/to/bert-data
jupyter lab notebooks/bert.ipynb

# DistilBERT (in a separate terminal, or after changing the variable)
export SENTIMENT_DISTILBERT_DATA_DIR=/path/to/distilbert-data
jupyter lab notebooks/distilbert.ipynb
```

Each notebook also supports its original Kaggle input directory as a fallback.

</details>

## What the notebooks produce

After execution, each notebook reports validation metrics and writes a `submission.csv` plus its plots to `artifacts/`.

The analysis includes:

- Accuracy, precision, recall, and F1 classification metrics
- Validation ROC curves and confusion matrices
- Training and validation loss curves
- Class balance, tweet length, emoji frequency, word clouds, and sentiment polarity
- Two dimensional visualizations of model embeddings

## Project layout

```text
.
├── notebooks/
│   ├── bert.ipynb
│   └── distilbert.ipynb
├── data/
│   ├── README.md
│   ├── bert/
│   │   ├── train.csv
│   │   ├── validation.csv
│   │   └── test.csv
│   └── distilbert/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
├── artifacts/             # Created when a notebook saves outputs
├── requirements.txt
└── LICENSE
```

## License and author

Released under the [MIT License](LICENSE).

Created by [Vaios Panagiotou](https://github.com/Vaios-Panagiotou).
