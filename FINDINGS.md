# Findings

What the data shows and how it shapes the model. The numbers come from running `python explore.py`, `python clean.py`, `python train.py` and `python compare_models.py`; percentages and totals are worked out from their output.

- **Training data:** 48,000 loads with prices, January to October 2025
- **To predict:** 12,000 loads without prices, November and December 2025

## Summary

| Finding | What it means for the model |
|---|---|
| Distance drives the price, and longer trips cost less per mile | Distance cannot be treated as a fixed price per mile |
| `quote_signal` flips its meaning between months | Leave it out |
| Prices climb at the end of each quarter | December is a quarter end, so the model needs a quarter-end feature |
| Prices creep up over the year | The model needs a time trend |
| 677 training prices are wrong | Remove them from training |
| Validation has more bad and missing values than training | Apply the same fixes to both files |
| 8 cities appear only in validation | Do not rely on city names alone |

## 1. What drives the price

- Distance and price have a rank correlation of **+0.98**, where 1 is a perfect match.
- Distance and price per mile have a rank correlation of **-0.74**: longer trips are cheaper per mile.

| Truck type | Median price per mile |
|---|---|
| Dry Van | $2.05 |
| Flatbed | $2.22 |
| Reefer | $2.31 |

## 2. `quote_signal` cannot be trusted

Rank correlation of `quote_signal` with price per mile and with distance:

| Month | With price per mile | With distance |
|---|---|---|
| January | +0.96 | -0.79 |
| February | +0.96 | -0.78 |
| March | +0.97 | -0.76 |
| April | -0.96 | +0.77 |
| May | -0.97 | +0.79 |
| June | +0.97 | -0.76 |
| July | -0.96 | +0.78 |
| **August** | **-0.02** | **+0.02** |
| September | +0.97 | -0.77 |
| October | -0.96 | +0.79 |
| **November** | unknown | **+0.02** |
| **December** | unknown | **+0.01** |

In some months it almost gives the price away, and in others it points the opposite way. Prices for November and December are unknown, but the link to distance can still be checked. It is close to zero, as in August, the one month when `quote_signal` had no link to price.

A random train/test split would hide this problem, because every month would appear on both sides. Validation therefore has to be split by date.

## 3. Two price patterns that `market_index` does not explain

**Prices creep up.** At the same market level, prices rise about **0.6% a month**.

**Prices climb at quarter end.** This is the change from the first 5 to the last 5 days of each month, with the market and the yearly trend removed:

| Month | Change |
|---|---|
| January | -0.3% |
| February | +0.0% |
| **March** | **+2.9%** |
| April | +0.7% |
| May | -0.3% |
| **June** | **+3.3%** |
| July | -0.5% |
| August | +0.3% |
| **September** | **+3.6%** |
| October | +0.1% |

December is also a quarter end, but it is not in the training data. A model that only sees the month number cannot know that December should climb.

## 4. Data-quality issues

| Issue | Training (48,000) | Validation (12,000) |
|---|---|---|
| Negative weight | 292 (0.6%) | 145 (1.2%) |
| Missing weight | 300 (0.6%) | 165 (1.4%) |
| Missing `market_index` | 374 (0.8%) | 249 (2.1%) |
| Duplicate `load_id` | 0 | 0 |
| Price under 0.6x similar loads | 337 | unknown |
| Price over 1.6x similar loads | 340 | unknown |

"Similar loads" have the same truck type and a similar distance.

**The extreme prices are recording errors, not unusual loads.** In the months where `quote_signal` tracks the true price per mile, it is about 3.3x the too-low prices and 0.3x the too-high ones. It shows a normal price for the same loads.

### How each issue was fixed

`clean.py` applies these fixes and saves the results in `cleaned_data/`.

| Issue | Fix | Why |
|---|---|---|
| Negative weight | Remove the minus sign | The sizes are normal, so it is a sign error |
| Missing weight | Use the median weight for that truck type, taken from training | Keeps the load without inventing an unusual weight |
| Missing `market_index` | Use the median of the other loads on the same day | The index changes mostly from day to day |
| Wrong price | Remove the load, in training only | The true price is unknown, and a wrong one would mislead the model |

The price limits (0.6x and 1.6x) do not cut into good data. Normal loads sit between 0.82x and 1.26x of similar loads, wrong prices are below 0.47x or above 2.10x, and nothing falls in between.

**Result:** 47,323 of 48,000 training loads remain (98.6%). All 12,000 validation loads are kept, because each one needs a prediction.

## 5. Cities that never appear in training

Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk and San Diego appear only in validation. They affect **1,447 of the 12,000 loads** (12%).

## 6. Testing on later months

The real task is to train on January to October and predict November and December. The tests copy that: the model always predicts months that come after everything it was trained on.

- **Main test:** train on January to August, predict September and October
- **Second test:** train on January to June, predict July and August

Each test month is reported separately. August matters most for judging `quote_signal`, because it is the only training month where that column behaves as it does in November and December.

### Simple baseline

The first model uses only distance, truck type, weight and `market_index`. It is a linear model on the log of the price, so each effect is a percentage change.

| Trained on | Tested on | Average miss | Average miss ($) | Bias |
|---|---|---|---|---|
| January to August | September | 5.01% | $117.93 | -4.72% |
| January to August | October | 4.25% | $97.20 | -3.88% |
| January to June | July | 2.65% | $57.97 | -0.80% |
| January to June | August | 3.19% | $69.50 | -2.30% |

Bias is the average error with its sign, so a negative bias means the model guesses too low. **The baseline guesses too low in every test month, and most of the September and October error is bias.** This fits the patterns in section 3, which the baseline does not know about: prices creep up over the year and climb at quarter end.

### Adding the time trend and quarter-end climb

Two features cover the patterns from section 3:

- **Time trend:** the number of days since 1 January 2025. It continues into November and December.
- **Quarter-end climb:** rises evenly from 0 to 1 through March, June, September and December, and is 0 in other months. Each truck type gets its own climb. Because it is not tied to a month number, it also works for December, which is not in training.

Average miss in each test month:

| Model | September | October | July | August |
|---|---|---|---|---|
| Baseline | 5.01% | 4.25% | 2.65% | 3.19% |
| + trend only | 3.17% | 2.63% | 3.73% | 5.88% |
| + quarter end only | 3.61% | 4.50% | 2.91% | 3.54% |
| **+ both** | **2.53%** | **2.64%** | **2.59%** | **2.97%** |

**The two features need each other.** With the trend alone, July and August get worse: training ends in June, so the model mistakes June's quarter-end climb for a fast yearly rise. With both, every test month beats the baseline.

The bias also shrinks. In September it goes from -4.72% to +0.13%, and in October from -3.88% to -0.82%.

The quarter-end pattern was first noticed while exploring all ten months, so the September result may be slightly flattering.

### Adding cities, including ones the model has never seen

Each city gets its own price effect, shared between pickup and delivery. A city that is not in training borrows the effect of the nearest city that is, using the coordinates in the data.

| Model | September | October | July | August |
|---|---|---|---|---|
| Trend + quarter end | 2.53% | 2.64% | 2.59% | 2.97% |
| **+ cities** | **1.54%** | **1.73%** | **1.66%** | **2.10%** |

All 64 cities in the test months also appear in training, so this table does not test new cities. A second test does: it hides 8 known cities at a time, trains on January to August without them, and prices the September and October loads that touch them. After 8 rounds, every city has been hidden once.

| Model | Average miss on hidden cities |
|---|---|
| Trend + quarter end | 2.63% |
| **+ cities** | **1.68%** |

**Unseen cities are priced about as well as known ones** (1.68%, against 1.54% and 1.73% for all loads in the same two months).

### Bending the distance and weight curves

Comparing with a tree model (section 7) showed that the formula was missing some shape in distance and weight. Three extra features let the effect of distance change below 150 miles, and the effect of weight change above 20,000 and 40,000 lb.

| Model | September | October | July | August | Hidden cities |
|---|---|---|---|---|---|
| Trend + quarter end + cities | 1.54% | 1.73% | 1.66% | 2.10% | 1.68% |
| **+ curves (final model)** | **1.42%** | **1.63%** | **1.58%** | **2.05%** | **1.57%** |

### What is measured

Wrong prices were removed before testing, so these errors are measured on valid prices only.

## 7. Choosing the model

`compare_models.py` tests the final model against gradient-boosted trees on the same later months. The tree gets the same information, with coordinates in place of city names.

| Model | September | October | July | August |
|---|---|---|---|---|
| **Our model** | **1.42%** | **1.63%** | **1.58%** | **2.05%** |
| Tree | 1.57% | 2.27% | 2.07% | 2.40% |
| Our model + tree on its leftover errors | 1.38% | 1.61% | 1.60% | 2.17% |

- **The tree is worse in every month.** Trees cannot continue a trend past the dates they were trained on, and this task is all about later dates.
- **Adding a tree on top does not pay off.** It is slightly better in two months and slightly worse in the other two.

The simple model is kept. It is at least as accurate, and every effect in it can be read as a percentage.

### Does `quote_signal` help?

| Model | September | October | July | August |
|---|---|---|---|---|
| Our model | 1.42% | 1.63% | 1.58% | 2.05% |
| Our model with `quote_signal` | 1.41% | 1.65% | 1.58% | 2.04% |
| Tree | 1.57% | 2.27% | 2.07% | 2.40% |
| Tree with `quote_signal` | 1.67% | 2.11% | 1.68% | **3.49%** |

- **Our model gains nothing from it,** because its opposite meanings in different months cancel out.
- **For the tree it is a gamble.** It helps in July and October but makes August much worse, and August is the month that behaves like November and December (section 2).
- **A random split would have hidden this.** Tested on a random 20% of loads, the tree improves from 1.53% to 1.34% with `quote_signal`, which makes it look like a good feature.

`quote_signal` is left out.

## 8. Final predictions

`train.py` trains the final model on all 47,323 cleaned loads from January to October, then writes two files:

- `validation_predictions.csv`: one predicted rate for each of the 12,000 validation loads
- `december_predictions.csv`: the 31 days for the December chart (created when you run the script, not stored in the repo)

Both pass the checks in the provided `score.py`.

### The December chart

The chart prices one fixed load for every day in December: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. Its input file has no coordinates or `market_index`. `clean.py` takes the coordinates of both cities from training, and each day's median `market_index` from the validation loads of the same day.

The predicted rate runs from **$821 to $868** and shows two patterns:

- **A weekly wave.** Prices peak around Wednesday and Thursday and dip around Sunday, following `market_index`.
- **A climb through the month.** The same weekday costs more later on: $841 on Wednesday 3 December and $868 on Wednesday 31 December (+3%). This comes from the quarter-end climb and the yearly trend.

25 December is priced like any other Thursday, because training contains no Christmas to learn from.

## Limits

- The features were chosen using these same test months, so the error on November and December could be somewhat higher.
- There is only one year of data, so the December climb is an assumption based on three earlier quarter ends.
- Training has no November or December, so any Thanksgiving or Christmas effect cannot be learned.
