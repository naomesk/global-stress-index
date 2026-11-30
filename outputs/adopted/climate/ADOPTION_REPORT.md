# Adoption report: climate

* Source file: `climate_full_cleaned.csv` (copy kept in `data/submissions/climate/`)
* Rows kept: all
* Year column: `year`; years 1959-2025
* Command: `python -m tools.adopt convert --domain climate --file climate/data/clean/climate_full_cleaned.csv --indicators temp_anomaly,co2_ppm,owid_co2_per_capita,owid_methane,owid_nitrous_oxide --pca`

## Indicators

| Original column | Name used | Weight | Higher means | Extra steps | Scenario rule |
|---|---|---|---|---|---|
| temp_anomaly | temp_anomaly | 0.439 | higher value | none | trend_scaled |
| co2_ppm | co2_ppm | 0.454 | higher value | none | trend_scaled |
| owid_co2_per_capita | owid_co2_per_capita | 0.422 | higher value | none | trend_scaled |
| owid_methane | owid_methane | 0.462 | higher value | none | trend_scaled |
| owid_nitrous_oxide | owid_nitrous_oxide | 0.458 | higher value | none | trend_scaled |

## Cleaning

| series              |   observed |   interpolated |   edge_filled |
|:--------------------|-----------:|---------------:|--------------:|
| temp_anomaly        |         66 |              0 |             0 |
| co2_ppm             |         66 |              0 |             0 |
| owid_co2_per_capita |         66 |              0 |             0 |
| owid_methane        |         66 |              0 |             0 |
| owid_nitrous_oxide  |         66 |              0 |             0 |

## Notes

* PCA first component explains 92.9%; loadings temp_anomaly=0.44, co2_ppm=0.45, owid_co2_per_capita=0.42, owid_methane=0.46, owid_nitrous_oxide=0.46

## Checks to read before you trust it

* No automatic warnings. Still look at the figure and the score over time.

## Domain models (same set every module runs)

```
{
  "domain": "climate",
  "best_model_on_test": "Linear trend",
  "best_MAE": 0.09814177188470628,
  "naive_last_MAE": 0.24185431105581856,
  "best_k_by_silhouette": 3,
  "extreme_years": []
}
```

Write down any choice you made here (flipped columns, weights, filled years) in the report's Methodology.
