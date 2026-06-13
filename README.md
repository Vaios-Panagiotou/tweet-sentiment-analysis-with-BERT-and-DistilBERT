# Tweet Sentiment Classifiers: BERT & DistilBERT

## Table of Contents
- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Project Structure](#project-structure)
- [Pipeline Walkthrough](#pipeline-walkthrough)
- [Results](#results)
- [Usage](#usage)
- [License](#license)
- [Contact](#contact)

## Overview

This project implements two tweet sentiment classification pipelines using HuggingFace Transformers:
- BERT-base binary classifier
- DistilBERT binary classifier

Both models include:
- Preprocessing: emoji conversion, contraction expansion, punctuation normalization
- Tokenization: using HuggingFace tokenizers
- Classification: Binary (Positive vs Negative)
- Handling class imbalance
- Analysis: ROC, Confusion Matrix, t-SNE, and visual analysis

## Prerequisites

Install the required dependencies:

```bash
pip install torch transformers datasets evaluate contractions scikit-learn matplotlib seaborn textblob emoji wordcloud tqdm
```

The notebook also downloads the NLTK tokenizer and pretrained BERT/DistilBERT weights via HuggingFace.

## Project Structure

```text
tweet-sentiment-bert/
├── bert.ipynb              # BERT-base model pipeline
├── Distilbert.ipynb        # DistilBERT model pipeline
├── requirements.txt        # Python dependencies
└── LICENSE                 # MIT license
```

## Pipeline Walkthrough

- **Setup & Imports**: Install essential libraries and set global seeds.
- **Data Loading**: Load train/val/test CSV files and apply custom tweet preprocessing.
- **Tokenization & Datasets**: HuggingFace tokenizer with custom PyTorch datasets and DataLoaders.
- **Model Architecture**: Base encoder + Dropout + Linear classifier.
- **Class Imbalance**: Compute class weights with scikit-learn and use weighted CrossEntropy loss.
- **Training Loop**: Optimizer (AdamW), Scheduler (Cosine with Restarts). Tracks accuracy, loss, and F1-score.
- **Visual Analysis**: ROC Curve, Confusion Matrix, Word Clouds, t-SNE embeddings, and sentiment distributions.
- **Submission**: Generate `submission.csv`.

## Results

### BERT-base

| Metric          | Value  |
|-----------------|--------|
| Accuracy        | ~0.85  |
| Precision       | ~0.85  |
| Recall          | ~0.85  |
| F1-Score        | ~0.85  |

### DistilBERT

| Metric          | Value  |
|-----------------|--------|
| Accuracy        | ~0.85  |
| Precision       | ~0.85  |
| Recall          | ~0.85  |
| F1-Score        | ~0.85  |

**Sample Visuals included in notebooks:**
- Word clouds (Raw vs Cleaned)
- Top emoji frequency
- Sentiment polarity histogram
- ROC curve (AUC shown)
- Confusion matrix
- t-SNE plots of [CLS] embeddings
- Learning curves

## Usage

Clone the repository:

```bash
git clone https://github.com/Alphawastaken/tweet-sentiment-classifiers-bert-distilbert.git
cd tweet-sentiment-classifiers-bert-distilbert
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebooks:

```bash
jupyter notebook
```

Open `bert.ipynb` or `Distilbert.ipynb` and run all cells.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for full terms.

## Contact

GitHub: [Vaios-Panagiotou](https://github.com/Vaios-Panagiotou)
