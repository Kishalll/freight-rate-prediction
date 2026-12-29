"""Fix the data-quality issues and save the cleaned files. Run: python clean.py"""
from pathlib import Path

import pandas as pd

from train import city_locations

OUT = Path("cleaned_data")


def price_vs_similar(df):
    """Price per mile divided by the median for the same truck type and a similar distance."""
    rate_per_mile = df["posted_rate"] / df["distance"]
    similar = rate_per_mile.groupby([pd.qcut(df["distance"], 20), df["equipment"]], observed=True)
    return rate_per_mile / similar.transform("median")


def clean(df, typical_weight):
    df = df.copy()
    # Negative weights are sign errors: their sizes and prices look like those of normal loads
    df["weight"] = df["weight"].abs().fillna(df["equipment"].map(typical_weight))
    # The index changes mostly from day to day, so the same day's median is the closest stand-in
    df["market_index"] = df["market_index"].fillna(df.groupby("date")["market_index"].transform("median"))
    if "posted_rate" in df:
        # Normal loads sit at 0.82-1.26x and bad ones below 0.47x or above 2.10x, with nothing in between
        df = df[price_vs_similar(df).between(0.6, 1.6)]
    return df


def complete_december(december, train, val):
    """The December chart file has no coordinates or market_index, so take them from the other files."""
    december = december.drop(columns="predicted_rate")
    cities = city_locations(train)
    for end in ["pickup", "delivery"]:
        december[f"{end}_lat"] = december[end].map(cities["lat"])
        december[f"{end}_lon"] = december[end].map(cities["lon"])
    december["market_index"] = december["date"].map(val.groupby("date")["market_index"].median())
    return december


def main():
    train = pd.read_csv("data/train_test.csv")
    val = pd.read_csv("data/validation.csv")
    typical_weight = train["weight"].abs().groupby(train["equipment"]).median()

    OUT.mkdir(exist_ok=True)
    for name, raw in {"train_test": train, "validation": val}.items():
        cleaned = clean(raw, typical_weight)
        assert (cleaned["weight"] > 0).all() and cleaned.notna().all().all(), f"{name} still has bad values"
        cleaned.to_csv(OUT / f"{name}_clean.csv", index=False, lineterminator="\n")
        print(f"{name}: {(raw['weight'] < 0).sum()} negative weights fixed, {raw['weight'].isna().sum()} missing weights "
              f"and {raw['market_index'].isna().sum()} missing market values filled, "
              f"{len(raw) - len(cleaned)} loads with wrong prices removed, {len(cleaned):,} loads saved")
    assert cleaned["load_id"].equals(val["load_id"]), "every validation load must be kept, in order"

    december = complete_december(pd.read_csv("data/december_chart_inputs.csv"), train, val)
    assert len(december) == 31 and december.notna().all().all(), "every December day needs all its inputs"
    december.to_csv(OUT / "december_clean.csv", index=False, lineterminator="\n")
    print("december: coordinates and daily market level added for 31 days")


if __name__ == "__main__":
    main()
