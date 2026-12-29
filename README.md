# Freight Rate Prediction

Predicts the price of a truckload from its route, distance, truck type, weight, date and market level. The model is trained on loads from January to October 2025 and predicts 12,000 loads from November and December 2025.

**Result:** when tested on later months it had not seen, the model was off by **1.4% to 2.1%** on average. A simple baseline was off by 2.7% to 5.0%.

The predictions are in [`validation_predictions.csv`](validation_predictions.csv). The full analysis is in [`FINDINGS.md`](FINDINGS.md).

## Setup

Tested with Python 3.13.

```bash
git clone https://github.com/Kishalll/freight-rate-prediction.git
cd freight-rate-prediction
python -m venv .venv
```

Activate the environment:

- Windows: `.venv\Scripts\activate`
- macOS or Linux: `source .venv/bin/activate`

Then install the packages:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python train.py
```

This tests the model on later months, trains it on all the data, and writes `validation_predictions.csv` and `december_predictions.csv`. It takes a few seconds and needs only the files in this repo.

To compare the model with tree models and test `quote_signal` (about 35 seconds):

```bash
python compare_models.py
```

### Steps that need the original assessment files

The original files are not in this repo. To run these steps, put the four original CSV files in `data/` with the names used in the assessment (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`), and put `score.py` in the main folder.

```bash
python explore.py   # print the key findings from the raw data
python clean.py     # rebuild cleaned_data/
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

Run `train.py` before `score.py`, because it creates `december_predictions.csv`.

## Summary

### Key findings

- **Distance drives the price,** and longer trips cost less per mile.
- **`quote_signal` is misleading.** It almost gives the price away in some months, points the opposite way in others, and looks like noise in November and December. It is left out.
- **Prices climb about 3% through March, June and September.** December is also a quarter end, so the model includes this climb.
- **Prices rise about 0.6% a month** at the same market level.

### Data-quality fixes

| Issue | Training | Validation | Fix |
|---|---|---|---|
| Negative weight | 292 | 145 | Removed the minus sign |
| Missing weight | 300 | 165 | Median for the truck type |
| Missing `market_index` | 374 | 249 | Median for the same day |
| Wrong price | 677 | unknown | Removed from training |

### Validation

The data is split by date, because the real task is to predict later months. A random split would have made `quote_signal` look useful.

| Average miss | September | October | July | August |
|---|---|---|---|---|
| Trained on | Jan-Aug | Jan-Aug | Jan-Jun | Jan-Jun |
| Baseline | 5.01% | 4.25% | 2.65% | 3.19% |
| Gradient-boosted trees | 1.57% | 2.27% | 2.07% | 2.40% |
| **Final model** | **1.42%** | **1.63%** | **1.58%** | **2.05%** |

### Model

The final model is a linear regression on the log of the price, so every effect is a percentage. It beat the tree model in every test month, because trees cannot continue a trend into months they have not seen.

Eight cities appear only in the validation data. Each one uses the price effect of the nearest city in training. When known cities were hidden to test this, the average miss was 1.57%.

### Limits

There is only one year of data, with no November or December in training. The December climb is based on three earlier quarter ends, and holiday effects cannot be learned.

## Files

| File | What it does |
|---|---|
| `explore.py` | Prints the key findings from the raw data |
| `clean.py` | Fixes the data-quality issues and writes `cleaned_data/` |
| `train.py` | Features, model, date-based validation and final predictions |
| `compare_models.py` | Tree model comparison and the `quote_signal` test |
| `FINDINGS.md` | Full analysis, with the reason for each choice |
| `cleaned_data/` | Cleaned training, validation and December data |
| `validation_predictions.csv` | Final predictions |
