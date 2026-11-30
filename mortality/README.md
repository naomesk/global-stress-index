# Mortality module

**Member:** Noé Challa · **Branch:** [`noe-demographics`](https://github.com/naomesk/global-stress-index/tree/noe-demographics)

This folder holds Noé's work from the `noe-demographics` branch, merged into `main` with its commit
history. Noé's original README is kept as [`ORIGINAL_README.md`](ORIGINAL_README.md).

## What is here

| File | What it does |
|---|---|
| `ML_4semester.ipynb` | Colab notebook: loads the crude death-rate and birth-rate data, checks missing values, duplicates, data types, year coverage and outliers (boxplots, highest values) |
| `crude-death-rate.csv` | Annual crude death rate per 1,000 people, 253 countries and regions, 1950-2023 (UN World Population Prospects via Our World in Data) |
| `crude-birth-rate.csv` | Crude birth rate, same coverage |

The notebook found no missing values or duplicates, and showed that the highest death rates
(Rwanda 1994, Cambodia 1975-1978) are real events, not errors.

## What the final project uses

The mortality domain is the **World** crude death rate from `crude-death-rate.csv`:

```bash
python -m tools.adopt convert --domain mortality --file mortality/crude-death-rate.csv \
    --filter Entity=World --indicators "Annual crude death rate"
```

`run_all.py` runs this step. The series is standardized (higher = more stress); 2024 repeats 2023
because the data ends in 2023. Birth rate was cleaned but stays out of the score, because a falling
birth rate has no clear stress direction. The trend, Random Forest and K-means results for the death
rate, and every choice made, are in `outputs/adopted/mortality/`.
