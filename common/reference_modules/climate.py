"""MODULE 2 - climate (owner: the climate member).

Run:  python -m common.reference_modules.climate

Reads   data/raw/gistemp/GLB.Ts+dSST.csv        (temperature anomaly)
        data/raw/noaa/co2_annmean_mlo.csv       (CO2 ppm)
        data/raw/owid-co2-data.csv              (CO2 per capita, methane, nitrous oxide)
Writes  data/processed/climate.csv, climate_meta.json
        outputs/climate/    (cleaning log, PCA table, correlations, test errors, figures)

Steps
  1. Clean each series to one value per year (gaps interpolated, logged).
  2. Check redundancy: candidate columns with |r| > 0.98 are flagged. Total CO2
     and total greenhouse gases are NOT used because they are near copies of
     the others (see correlations.csv).
  3. Standardize the five climate indicators and compress them into ONE score
     with PCA (first component). The loadings become the indicator weights.
  4. Run the domain ML (trend fits, naive baselines, Random Forest on lags,
     K-means model selection, extreme years).
"""
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import config
from common import io, plotting, prep
from common.contract import save_domain
from common.models import run_domain_models

OUT = config.OUTPUTS / "climate"

# The five indicators that enter the index (all: higher = more stress).
INDICATORS = ["temp_anomaly", "co2_ppm", "co2_per_capita", "methane", "nitrous_oxide"]
# Extra columns only used to show redundancy.
REDUNDANCY_CANDIDATES = {"co2": "co2", "total_ghg": "total_ghg"}


def main():
    log = prep.CleaningLog()
    owid = io.load_owid_world()

    series = {
        "temp_anomaly": io.load_gistemp(),
        "co2_ppm": io.load_noaa_co2(),
        "co2_per_capita": owid["co2_per_capita"],
        "methane": owid["methane"],
        "nitrous_oxide": owid["nitrous_oxide"],
    }
    cleaned = pd.DataFrame({n: prep.clean_series(s, n, log) for n, s in series.items()})

    # ---- redundancy check (information for the report, not used in the index)
    extras = {}
    for label, col in REDUNDANCY_CANDIDATES.items():
        if col in owid.columns:
            extras[label] = prep.clean_series(owid[col], label, log)
    check = pd.concat([cleaned, pd.DataFrame(extras)], axis=1)
    corr = check.corr()
    OUT.mkdir(parents=True, exist_ok=True)
    corr.to_csv(OUT / "correlations.csv")
    flagged = [(a, b, float(corr.loc[a, b])) for i, a in enumerate(corr.columns)
               for b in corr.columns[i + 1:] if abs(corr.loc[a, b]) > 0.98]
    pd.DataFrame(flagged, columns=["a", "b", "pearson_r"]).to_csv(OUT / "redundant_pairs.csv", index=False)

    # ---- PCA: five standardized indicators -> one climate score
    z = pd.DataFrame({n: prep.standardize(cleaned[n]) for n in INDICATORS})
    pca = PCA(n_components=len(INDICATORS), random_state=config.SEED).fit(z.values)
    loadings = pca.components_[0].copy()
    if loadings.sum() < 0:           # fix the arbitrary sign: higher score = more stress
        loadings = -loadings
    pd.DataFrame({
        "indicator": INDICATORS, "pc1_loading": loadings,
    }).to_csv(OUT / "pca_loadings.csv", index=False)
    pd.DataFrame({
        "component": range(1, len(INDICATORS) + 1),
        "explained_variance_ratio": pca.explained_variance_ratio_,
    }).to_csv(OUT / "pca_explained_variance.csv", index=False)
    if (loadings <= 0).any():
        print("WARNING: a climate indicator has a non-positive PC1 loading; check the data.")

    indicators = [
        prep.Indicator(n, orientation=1, weight=float(w),
                       projection="trend_scaled")   # climate slopes are scaled by scenario
        for n, w in zip(INDICATORS, loadings)
    ]
    table, meta = prep.build_domain("climate", cleaned, indicators)
    meta["pca_first_component_variance"] = float(pca.explained_variance_ratio_[0])
    save_domain("climate", table, meta)

    # ---- your ML
    summary = {"pca_first_component_variance": float(pca.explained_variance_ratio_[0]),
               "pc1_loadings": dict(zip(INDICATORS, map(float, loadings))),
               "redundant_pairs": flagged,
               "climate": run_domain_models("climate", table, meta, OUT)}
    log.frame().to_csv(OUT / "cleaning_log.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- figures
    fig, ax = plotting.new_axes("Standardized value (higher = more stress)")
    for n in INDICATORS:
        ax.plot(table.index, table[f"{n}_z"], lw=1.0, alpha=0.8, label=n)
    ax.plot(table.index, table["score"], color="black", lw=2.0, label="climate score (PCA)")
    plotting.finish(fig, ax, OUT / "climate_indicators_and_score.png")

    print(f"[climate] done. PC1 explains {pca.explained_variance_ratio_[0]:.1%} of the variance; "
          f"loadings {np.round(loadings, 2).tolist()}")
    print(f"[climate] wrote data/processed/climate.csv; results in {OUT}")


if __name__ == "__main__":
    main()
