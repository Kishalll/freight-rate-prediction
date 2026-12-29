"""Train the freight rate model and test it on later months. Run: python train.py"""
import numpy as np
import pandas as pd

# Test months always come after the training months, like the real task (train to October, predict Nov-Dec)
SPLITS = [
    {"train_until": 8, "test": [9, 10]},
    {"train_until": 6, "test": [7, 8]},
]


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def features(df):
    log_distance = np.log(df["distance"])
    return pd.DataFrame({
        "constant": 1.0,
        "log_distance": log_distance,
        "log_distance_squared": log_distance**2,  # lets the effect of distance bend on long trips
        "flatbed": df["equipment"].eq("Flatbed").astype(float),
        "reefer": df["equipment"].eq("Reefer").astype(float),
        "weight": df["weight"],
        "market_index": df["market_index"],
    })


def fit(df):
    """Linear model on the log of the price, so every effect is a percentage change."""
    X = features(df)
    return pd.Series(np.linalg.lstsq(X, np.log(df["posted_rate"]), rcond=None)[0], X.columns)


def predict(model, df):
    return np.exp(features(df) @ model)


def validate(df):
    month = df["date"].dt.month
    rows = []
    for split in SPLITS:
        train = df[month <= split["train_until"]]
        model = fit(train)
        for test_month in split["test"]:
            test = df[month == test_month]
            assert train["date"].max() < test["date"].min(), "test loads must be later than training loads"
            miss = predict(model, test) - test["posted_rate"]
            percent = miss / test["posted_rate"] * 100
            rows.append({
                "trained on": f"months 1-{split['train_until']}", "tested on": f"month {test_month}",
                "loads": len(test), "average miss %": percent.abs().mean(),
                "average miss $": miss.abs().mean(), "bias %": percent.mean(),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    train_data = load("cleaned_data/train_test_clean.csv")
    print(validate(train_data).round(2).to_string(index=False))
