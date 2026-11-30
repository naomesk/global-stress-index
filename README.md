# End of the World: A Global Stress Index and Peak Forecasting

Woosong University · Introduction to Machine Learning · Fall 2026

One yearly index for 1959-2024 built from climate, mortality, disaster and pandemic data, grouped
into calm, stressed and crisis periods and projected to 2100 under three climate scenarios.
**A data-driven hypothesis, not a prediction of a real "end of the world".**

Report and reproduction guide: the GitHub Pages site built from `docs/`.
Reproduce everything in Google Colab: [`notebooks/Global_Stress_Index_Colab.ipynb`](notebooks/Global_Stress_Index_Colab.ipynb).

## Who did what

| Folder | Domain | Member | Branch |
|---|---|---|---|
| [`climate/`](climate/) | Climate (temperature, CO2, methane, N2O; PCA) | Nur Shevval Rasim Kyzy | `nur-climate` |
| [`mortality/`](mortality/) | Mortality (crude death and birth rates) | Noé Challa | `noe-demographics` |
| [`disasters_pandemics/`](disasters_pandemics/) | Disasters and pandemic; supervised, unsupervised and semi-supervised methods | Naomi Eskinder Woudneh | `naomi-disasters-pandemics` |
| [`integration/`](integration/) | Index, periods, label spreading, scenarios, evaluation | Naomi Eskinder Woudneh | `main` |

Each folder has a README naming its branch and what the final project uses from it.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m tools.fetch_data             # public raw files (population, COVID-19, ...)
python run_all.py                      # disasters_pandemics module + members' work + index
python -m pytest -q                    # tests (they use synthetic data in a temporary folder)
```

Results go to `outputs/`; `outputs/combined/INTEGRATION_STATUS.md` shows where each domain came from.

## Layout

```
climate/  mortality/  disasters_pandemics/  integration/   one folder per contribution (see above)
config.py              shared settings: years 1959-2024, train/test split, seeds, scenarios
common/                shared cleaning, hand-off format, models, plotting
common/reference_modules/   reference climate and mortality modules (used by the tests)
tools/                 fetch_data (downloads), adopt (converts members' work), build_report_page
data/raw/              raw downloads (only the OWID disaster file is stored)
data/processed/        one standardized table per domain, the input of integration/
outputs/               results of every module and of the index
docs/                  GitHub Pages site: report and reproduction guide
notebooks/             one Colab notebook that reproduces every result
tests/                 automated checks
make_stub_data.py      synthetic data for testing without downloads
```

## Main results

* The index peaked in 2021 (COVID-19); 1959-1961 were also high (mortality and disaster deaths).
* K-means: 45 calm, 14 stressed and 7 crisis years. Label spreading from 14 known years recovered 87% of the other 52.
* No peak before 2100 in any scenario: about 51, 86 and 120 points in 2100; crisis level first reached in about 2085 (baseline) and 2065 (pessimistic).
* On 2016-2024 the forecasting models did not clearly beat naive guesses, because the test years contain the only pandemic.
* As classifications: KNN, SVM and Random Forest recover the periods with 89-95% cross-validated accuracy (Random Forest macro F1 0.91, ROC AUC 0.98); none forecasts next year's period better than repeating last year's (44% vs 78%). Confusion matrices and all scores: `outputs/combined/classification_metrics.csv`.

## Method choices

* Window 1959-2024, train 1959-2015, test 2016-2024, never shuffled; seed 42 everywhere.
* Every indicator standardized with z-scores over 1959-2024 and oriented so higher means more stress.
* Disaster and COVID-19 deaths per million, then log(1 + x).
* Equal weights for the four domains; PCA weights inside the climate domain.
* Scenarios extend each indicator's last-20-year trend; climate trends x 0.5 / 1.0 / 1.5; no new pandemic.
