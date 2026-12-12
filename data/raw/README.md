# Dataset format

Place the three CSV files used by the notebooks in this directory:

| File | Required columns |
| --- | --- |
| `train_dataset.csv` | `Text`, `Label` |
| `val_dataset.csv` | `Text`, `Label` |
| `test_dataset.csv` | `ID`, `Text` |

Labels are binary: `0` for negative sentiment and `1` for positive sentiment. The test file's `ID` values are preserved in the generated predictions.

To use a dataset directory elsewhere, set `SENTIMENT_DATA_DIR` before starting Jupyter.
