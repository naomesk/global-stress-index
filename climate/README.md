# Climate module

**Member:** Nur Shevval Rasim Kyzy · **Branch:** [`nur-climate`](https://github.com/naomesk/global-stress-index/tree/nur-climate)

This folder holds Nur's work from the `nur-climate` branch, merged into `main` with its commit history.
Nur's original README is kept as [`ORIGINAL_README.md`](ORIGINAL_README.md).

## What is here

| File | What it does |
|---|---|
| `clean_data_gistemp.py` | NASA GISTEMP: yearly temperature anomaly (J-D), outlier check |
| `clean_co2_and_merge.py` | NOAA Mauna Loa CO2, merged with temperature |
| `clean_owid_and_merge.py` | OWID CO2 data (CO2 per capita, methane, N2O, population), merged into `data/clean/climate_full_cleaned.csv` |
| `clean_demography.py`, `clean_disasters.py`, `end_of_the_world.py`, `run_all.py` | Nur's first end-to-end pipeline (all four domains, index, K-means, label spreading, scenarios), which produced the first draft of the report |
| `data/raw/`, `data/clean/`, `outputs/` | Nur's downloads, cleaned tables and first-draft results |

## What the final project uses

The climate domain is built from `data/clean/climate_full_cleaned.csv` with five indicators:
temperature anomaly, Mauna Loa CO2, CO2 per capita, methane and nitrous oxide. Total CO2 and total
greenhouse gases were dropped because they correlate at about 1.00 with the others.

```bash
python -m tools.adopt convert --domain climate --file climate/data/clean/climate_full_cleaned.csv \
    --indicators temp_anomaly,co2_ppm,owid_co2_per_capita,owid_methane,owid_nitrous_oxide --pca
```

`run_all.py` runs this step. The indicators are standardized and weighted by the first principal
component (92.9% of the variance, loadings 0.42-0.46), then extended in the scenarios with their
last-20-year trend times 0.5, 1.0 or 1.5. Every choice is recorded in
`outputs/adopted/climate/ADOPTION_REPORT.md`, and the module's model results are in the same folder.

Nur's disaster cleaning (`clean_disasters.py`) used the same Our World in Data file as the final
disasters module. The OWID COVID-19 file from the branch (98 MB) is not kept in this folder; it stays
in the branch history and `python -m tools.fetch_data` downloads it.
