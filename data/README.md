# Dataset layout

The notebooks use model-specific input folders:

```text
data/
├── bert/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── distilbert/
    ├── train.csv
    ├── validation.csv
    └── test.csv
```

For both models, `train.csv` and `validation.csv` require `Text` and `Label` columns. `test.csv` requires `ID` and `Text`; the notebooks retain these IDs in the prediction file. Labels are `0` for negative sentiment and `1` for positive sentiment.

The BERT notebook defaults to `data/bert/` and accepts `SENTIMENT_BERT_DATA_DIR`. The DistilBERT notebook defaults to `data/distilbert/` and accepts `SENTIMENT_DISTILBERT_DATA_DIR`.
