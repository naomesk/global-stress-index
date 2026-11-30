# Integration

**Member:** Naomi Eskinder Woudneh (integrator) · **Branch:** `main`

Combines the four domains into the Global Stress Index.

```bash
python run_all.py                  # whole project: disasters_pandemics module, members' work, then this step
python -m integration.combine      # this step only
```

`combine.py` reads `data/processed/<domain>.csv` and `<domain>_meta.json` for climate, mortality,
disasters and pandemic, and writes `outputs/combined/`:

* the index (equal-weight average of the four domain scores, rescaled to 0-100)
* K-means periods (calm, stressed, crisis) and label spreading as a semi-supervised check
* trend fits, Random Forest and naive baselines on 2016-2024 (MAE, RMSE)
* KNN, SVM and Random Forest classifiers of the periods (5-fold cross-validation, and next year's period on
  2016-2024), scored with confusion matrices, accuracy, precision, recall, F1, specificity and ROC AUC
* scenarios to 2100 (climate trend x 0.5, 1.0, 1.5)
* `INTEGRATION_STATUS.md`: where each domain came from

How each member's work was brought in is described in `climate/README.md` and `mortality/README.md`.
The conversions use `tools/adopt.py`; every choice is recorded in `outputs/adopted/<domain>/ADOPTION_REPORT.md`.
