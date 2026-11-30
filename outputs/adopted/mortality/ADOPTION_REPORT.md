# Adoption report: mortality

* Source file: `crude-death-rate.csv` (copy kept in `data/submissions/mortality/`)
* Rows kept: `Entity=World`
* Year column: `Year`; years 1950-2023
* Command: `python -m tools.adopt convert --domain mortality --file mortality/crude-death-rate.csv --filter Entity=World --indicators Annual crude death rate`

## Indicators

| Original column | Name used | Weight | Higher means | Extra steps | Scenario rule |
|---|---|---|---|---|---|
| Annual crude death rate | annual_crude_death_rate | 1.000 | higher value | none | trend |

## Cleaning

| series                  |   observed |   interpolated |   edge_filled |
|:------------------------|-----------:|---------------:|--------------:|
| annual_crude_death_rate |         65 |              0 |             1 |

## Checks to read before you trust it

* No automatic warnings. Still look at the figure and the score over time.

## Domain models (same set every module runs)

```
{
  "domain": "mortality",
  "best_model_on_test": "Naive: last value",
  "best_MAE": 0.09678643529238001,
  "naive_last_MAE": 0.09678643529238001,
  "best_k_by_silhouette": 2,
  "extreme_years": [
    1959,
    1960,
    1961
  ]
}
```

Write down any choice you made here (flipped columns, weights, filled years) in the report's Methodology.
