"""Test the freight rate model on later months, then train it on all the data and predict. Run: python train.py"""
import numpy as np
import pandas as pd

# Test months always come after the training months, like the real task (train to October, predict Nov-Dec)
SPLITS = [
    {"train_until": 8, "test": [9, 10]},
    {"train_until": 6, "test": [7, 8]},
]

BASELINE = ["constant", "log_distance", "log_distance_squared", "flatbed", "reefer", "weight", "market_index"]
QUARTER_END = ["quarter_end", "quarter_end_flatbed", "quarter_end_reefer"]
CURVES = ["short_trip", "weight_over_20000", "weight_over_40000"]
MODELS = {
    "baseline": BASELINE,
    "+ trend only": BASELINE + ["trend"],
    "+ quarter end only": BASELINE + QUARTER_END,
    "+ both": BASELINE + ["trend"] + QUARTER_END,
    "+ both + cities": BASELINE + ["trend"] + QUARTER_END + ["cities"],
    "+ both + cities + curves": BASELINE + ["trend"] + QUARTER_END + ["cities"] + CURVES,
}
FINAL = MODELS["+ both + cities + curves"]


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def features(df):
    log_distance = np.log(df["distance"])
    flatbed = df["equipment"].eq("Flatbed").astype(float)
    reefer = df["equipment"].eq("Reefer").astype(float)
    date = df["date"].dt
    # Climbs from 0 to 1 through March, June, September and December, and is 0 in other months
    quarter_end = (date.month % 3 == 0) * date.day / date.days_in_month
    return pd.DataFrame({
        "constant": 1.0,
        "log_distance": log_distance,
        "log_distance_squared": log_distance**2,  # lets the effect of distance bend on long trips
        "flatbed": flatbed,
        "reefer": reefer,
        "weight": df["weight"],
        "market_index": df["market_index"],
        "trend": (df["date"] - pd.Timestamp("2025-01-01")).dt.days / 365,
        "quarter_end": quarter_end,
        "quarter_end_flatbed": quarter_end * flatbed,  # the climb is steeper for these trucks
        "quarter_end_reefer": quarter_end * reefer,
        # Let the distance and weight effects change slope at these points
        "short_trip": (np.log(150) - log_distance).clip(lower=0),
        "weight_over_20000": (df["weight"] - 20_000).clip(lower=0),
        "weight_over_40000": (df["weight"] - 40_000).clip(lower=0),
    })


def city_locations(df):
    ends = [df[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1) for end in ["pickup", "delivery"]]
    return pd.concat(ends).drop_duplicates("city").set_index("city").sort_index()


def nearest_known(cities, known):
    """Map each city to itself if the model was trained on it, otherwise to the closest city it was trained on."""
    def closest(city):
        # A degree of longitude is shorter than a degree of latitude away from the equator
        east_west = (known["lon"] - city["lon"]) * np.cos(np.radians(city["lat"]))
        return np.hypot(known["lat"] - city["lat"], east_west).idxmin()
    return {name: name if name in known.index else closest(city) for name, city in cities.iterrows()}


def city_counts(df, known):
    """One column per known city: how many ends of the trip are there. Pickup and delivery affect price equally."""
    match = nearest_known(city_locations(df), known)
    pickup, delivery = df["pickup"].map(match), df["delivery"].map(match)
    return pd.DataFrame({city: (pickup == city).astype(float) + (delivery == city) for city in known.index})


def inputs(df, columns, known):
    X = features(df)
    return pd.concat([city_counts(df, known) if c == "cities" else X[c] for c in columns], axis=1)


def fit(df, columns):
    """Linear model on the log of the price, so every effect is a percentage change."""
    known = city_locations(df)
    effects = np.linalg.lstsq(inputs(df, columns, known), np.log(df["posted_rate"]), rcond=None)[0]
    return columns, known, effects


def predict(model, df):
    columns, known, effects = model
    return np.exp(inputs(df, columns, known) @ effects)


def errors(model, test):
    miss = predict(model, test) - test["posted_rate"]
    percent = miss / test["posted_rate"] * 100
    return pd.DataFrame({"percent": percent, "dollars": miss})


def validate(df, columns):
    month = df["date"].dt.month
    rows = []
    for split in SPLITS:
        train = df[month <= split["train_until"]]
        model = fit(train, columns)
        for test_month in split["test"]:
            test = df[month == test_month]
            assert train["date"].max() < test["date"].min(), "test loads must be later than training loads"
            miss = errors(model, test)
            rows.append({
                "trained on": f"months 1-{split['train_until']}", "tested on": f"month {test_month}",
                "loads": len(test), "average miss %": miss["percent"].abs().mean(),
                "average miss $": miss["dollars"].abs().mean(), "bias %": miss["percent"].mean(),
            })
    return pd.DataFrame(rows)


def validate_hidden_cities(df, columns):
    """Average miss % on September-October loads that touch a city the model has never seen.

    Hides 8 cities at a time, like the 8 new ones in the validation file, until each city has been hidden once.
    """
    month = df["date"].dt.month
    cities = city_locations(df).index
    misses = []
    for group in range(8):
        hidden = cities[group::8]
        touches = df["pickup"].isin(hidden) | df["delivery"].isin(hidden)
        model = fit(df[(month <= 8) & ~touches], columns)
        assert not set(hidden) & set(model[1].index), "hidden cities must not be in training"
        misses.append(errors(model, df[(month >= 9) & touches])["percent"])
    return pd.concat(misses).abs().mean()


if __name__ == "__main__":
    train_data = load("cleaned_data/train_test_clean.csv")
    for name, columns in MODELS.items():
        print(f"\n{name}\n{validate(train_data, columns).round(2).to_string(index=False)}")

    print("\nAverage miss on cities hidden from training")
    for name in ["+ both", "+ both + cities", "+ both + cities + curves"]:
        print(f"{name}: {validate_hidden_cities(train_data, MODELS[name]):.2f}%")

    final_model = fit(train_data, FINAL)
    validation = load("cleaned_data/validation_clean.csv")
    validation["predicted_rate"] = predict(final_model, validation).round(2)
    validation[["load_id", "predicted_rate"]].to_csv("validation_predictions.csv", index=False, lineterminator="\n")

    december = load("cleaned_data/december_clean.csv")
    december["predicted_rate"] = predict(final_model, december).round(2)
    chart_columns = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    december[chart_columns].to_csv("december_predictions.csv", index=False, lineterminator="\n")
    print("\nSaved validation_predictions.csv and december_predictions.csv")
