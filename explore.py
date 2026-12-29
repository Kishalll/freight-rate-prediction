"""Key findings from the freight data. Run: python explore.py"""
import numpy as np
import pandas as pd

QUARTER_END = [3, 6, 9, 12]


def rank_corr(a, b):
    return a.rank().corr(b.rank())


def load(path):
    df = pd.read_csv(path, parse_dates=["date"])
    df["month"] = df["date"].dt.month
    return df


def section(title):
    print(f"\n=== {title} ===")


train = load("data/train_test.csv")
val = load("data/validation.csv")

# Price per mile, compared with loads of similar distance and the same truck type
train["rate_per_mile"] = train["posted_rate"] / train["distance"]
similar = train.groupby([pd.qcut(train["distance"], 20), "equipment"], observed=True)["rate_per_mile"]
train["vs_similar"] = train["rate_per_mile"] / similar.transform("median")
too_low, too_high = train["vs_similar"] < 0.6, train["vs_similar"] > 1.6
clean = train[~too_low & ~too_high].copy()

section("1. What drives the price")
print(f"Rank correlation, distance vs price:          {rank_corr(train['distance'], train['posted_rate']):+.3f}")
print(f"Rank correlation, distance vs price per mile: {rank_corr(train['distance'], train['rate_per_mile']):+.3f}")
print("Median price per mile by truck type:")
print(clean.groupby("equipment")["rate_per_mile"].median().round(2).to_string())

section("2. quote_signal cannot be trusted")
print("Rank correlation by month. Prices are unknown for Nov-Dec, but the link to distance matches August: none.")
print(pd.DataFrame({
    "with price per mile": {m: rank_corr(d["quote_signal"], d["rate_per_mile"]) for m, d in train.groupby("month")},
    "with distance": {m: rank_corr(d["quote_signal"], d["distance"]) for m, d in pd.concat([train, val]).groupby("month")},
}).rename_axis("month").round(2).to_string(na_rep="unknown"))

section("3. Prices climb at quarter end and creep up over the year")
daily = clean.groupby("date").agg(
    level=("vs_similar", lambda s: np.log(s).mean()), market=("market_index", "median"), month=("month", "first"))
year = (daily.index.dayofyear - 1) / 365
climb = daily["month"].isin(QUARTER_END) * daily.index.day / daily.index.days_in_month
X = np.column_stack([np.ones(len(daily)), daily["market"], year, climb])
_, market_effect, trend, _ = np.linalg.lstsq(X, daily["level"], rcond=None)[0]
print(f"Rise at the same market level: {trend / 12:.1%} a month")
beyond_market = daily["level"] - market_effect * daily["market"] - trend * year
month_climb = beyond_market.groupby(daily["month"]).agg(lambda s: s.iloc[-5:].mean() - s.iloc[:5].mean())
print("Change from the first 5 to the last 5 days of each month, market and trend removed:")
print(month_climb.map("{:+.1%}".format).to_string())
is_quarter_end = month_climb.index.isin(QUARTER_END)
assert month_climb[is_quarter_end].min() > month_climb[~is_quarter_end].max(), "quarter-end climb not found"

section("4. Data-quality issues")
print(pd.DataFrame({name: {
    "loads": len(d),
    "negative weight": (d["weight"] < 0).sum(),
    "missing weight": d["weight"].isna().sum(),
    "missing market_index": d["market_index"].isna().sum(),
    "duplicate load_id": d["load_id"].duplicated().sum(),
} for name, d in {"training": train, "validation": val}.items()}).to_string())
print(f"Training prices under 0.6x similar loads: {too_low.sum()}, over 1.6x: {too_high.sum()}")
# In these months quote_signal tracks the true price per mile, so it shows what the price should have been
honest = train["month"].isin([1, 2, 3, 6, 9])
quote_ratio = train["quote_signal"] / train["rate_per_mile"]
print(f"Months where quote_signal tracks price: it is {quote_ratio[honest & too_low].median():.1f}x the too-low prices "
      f"and {quote_ratio[honest & too_high].median():.1f}x the too-high ones, so these are recording errors")

section("5. Cities that never appear in training")
known = set(train["pickup"]) | set(train["delivery"])
new = sorted((set(val["pickup"]) | set(val["delivery"])) - known)
print(f"{', '.join(new)}: {(val['pickup'].isin(new) | val['delivery'].isin(new)).sum():,} of {len(val):,} validation loads")
