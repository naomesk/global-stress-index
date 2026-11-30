# Disasters and pandemic module

**Member:** Naomi Eskinder Woudneh · **Branch:** [`naomi-disasters-pandemics`](https://github.com/naomesk/global-stress-index/tree/naomi-disasters-pandemics) · merged into `main`

Builds the disasters and pandemic domains of the Global Stress Index and analyses them with
supervised, unsupervised and semi-supervised methods.

```bash
python -m tools.fetch_data              # world population and COVID-19 data
python -m disasters_pandemics.module    # writes data/processed/ and outputs/disasters_pandemics/
```

## Data

| Domain | Indicator | Source |
|---|---|---|
| Disasters | Natural-disaster deaths per million, log(1 + x) | EM-DAT processed by Our World in Data, `data/raw/disasters/annual-deaths-from-all-natural-disasters.csv` (multi-year events spread over their years, epidemics left out) |
| Pandemic | COVID-19 deaths per million, log(1 + x); 0 before 2020 | Our World in Data COVID-19 data |
| Both | World population | Our World in Data CO2 data |

The log transform cuts the skewness of disaster deaths per million from 3.2 to 1.0.
An EM-DAT export (free account, https://public.emdat.be) is optional: it adds the number of
reported events per type for the event-mix model.

## Methods

| Family | Method | Question |
|---|---|---|
| Supervised | Linear, quadratic and cubic trends; Random Forest on lags 1-2; two naive baselines | Can each domain score be forecast for 2016-2024 from 1959-2015? |
| Supervised | Random Forest and linear regression on event counts by type | Does the number and kind of reported events explain the death toll? |
| Unsupervised | K-means on (disaster score, pandemic score), k chosen by elbow and silhouette | Which years are ordinary, major-disaster or pandemic years? |
| Unsupervised | Isolation Forest, compared with a \|z\| > 2 rule | Which years are unusual? |
| Semi-supervised | Label spreading and self-training (logistic regression) from the 20% most typical years of each cluster | Can the clusters be recovered from a few known years? |
| Supervised | KNN, SVM and Random Forest classifiers, stratified 4-fold cross-validation | How well are the clusters recovered with all labels? |

Every class prediction is scored with a confusion matrix, accuracy, precision, recall, F1-score, specificity and
ROC AUC (`outputs/disasters_pandemics/classification_metrics.csv`, `confusion_matrices.csv`, `fig_dp6_confusion_matrices.png`).

## Results (real data)

* Forecasting the disaster score: Random Forest MAE 0.46, naive last value 0.54. Every pandemic model predicts no pandemic (MAE 1.98).
* Event mix: Random Forest MAE 0.85, worse than the naive guess (0.71). Reported events rose tenfold from 1960 to 2000 while deaths fell.
* K-means: 46 ordinary, 16 major-disaster and 4 pandemic years (2020-2023).
* Isolation Forest: 1960, 1961, 1965, 1970, 2010, 2022, 2023.
* Semi-supervised, from 15 known years: self-training 90% (macro F1 0.89), label spreading 86% (macro F1 0.85) of the 51 hidden years.
* Supervised classifiers, 4-fold CV: Random Forest 100%, KNN and SVM 98% accuracy on the death-rate indicators; 86-94% on the disaster-type profile.
* Isolation Forest against the |z| > 2 rule: 89% agreement, ROC AUC 0.96.

All tables and figures are in `outputs/disasters_pandemics/` (`summary.json` lists every number).
