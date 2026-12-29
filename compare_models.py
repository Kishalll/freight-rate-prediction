"""Compare the final model with tree models, and test what quote_signal does. Run: python compare_models.py"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from train import FINAL, SPLITS, city_locations, features, inputs, load

# The tree gets the same information as our model, with coordinates in place of city names
TREE_FEATURES = ["log_distance", "flatbed", "reefer", "weight", "market_index", "trend", "quarter_end"]
COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def tree_inputs(df, extra):
    return pd.concat([features(df)[TREE_FEATURES], df[COORDINATES + extra]], axis=1)


def linear(train, test, extra):
    known = city_locations(train)
    X, X_test = [inputs(df, FINAL, known).join(df[extra]) for df in (train, test)]
    return X_test @ np.linalg.lstsq(X, np.log(train["posted_rate"]), rcond=None)[0]


def tree(train, test, extra):
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0)
    return model.fit(tree_inputs(train, extra), np.log(train["posted_rate"])).predict(tree_inputs(test, extra))


def linear_then_tree(train, test, extra):
    """The tree learns only what our model gets wrong."""
    leftover = np.log(train["posted_rate"]) - linear(train, train, extra)
    model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, random_state=0)
    model.fit(tree_inputs(train, extra), leftover)
    return linear(train, test, extra) + model.predict(tree_inputs(test, extra))


def average_miss(log_prediction, test):
    return (np.exp(log_prediction) / test["posted_rate"] - 1).abs() * 100


def by_month(method, df, extra):
    month = df["date"].dt.month
    result = {}
    for split in SPLITS:
        test = df[month.isin(split["test"])]
        miss = average_miss(method(df[month <= split["train_until"]], test, extra), test)
        result.update({f"month {m}": miss[month[test.index] == m].mean() for m in split["test"]})
    return result


if __name__ == "__main__":
    data = load("cleaned_data/train_test_clean.csv")
    quote = ["quote_signal"]
    print("Average miss % on later months")
    print(pd.DataFrame({
        "our model": by_month(linear, data, []),
        "tree": by_month(tree, data, []),
        "our model + tree on leftovers": by_month(linear_then_tree, data, []),
        "our model with quote_signal": by_month(linear, data, quote),
        "tree with quote_signal": by_month(tree, data, quote),
    }).T.round(2).to_string())

    print("\nThe same tree tested on a random 20% of loads instead of later months")
    test = data.sample(frac=0.2, random_state=0)
    train = data.drop(test.index)
    for name, extra in {"tree": [], "tree with quote_signal": quote}.items():
        print(f"{name}: {average_miss(tree(train, test, extra), test).mean():.2f}%")
