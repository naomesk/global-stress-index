"""MODULE 3 - mortality / demographics (owner: the birth-rate and death-rate member).

Run:  python -m common.reference_modules.demographics

Reads   data/raw/worldbank/API_SP.DYN.CDRT.IN*.csv   (crude death rate)
        data/raw/worldbank/API_SP.DYN.CBRT.IN*.csv   (crude birth rate)
        data/raw/worldbank/API_SP.DYN.LE00.IN*.csv   (life expectancy at birth)
Writes  data/processed/mortality.csv, mortality_meta.json
        outputs/demographics/   (cleaning log, correlations, test errors, figures)

Steps
  1. Clean the three World Bank series (they start in 1960, so 1959 repeats 1960).
  2. Cleaned together, but only the DEATH RATE enters the stress score.
     Birth rate has no clear 'stress' direction (a falling birth rate is not
     obviously bad) and life expectancy correlates about -0.97 with the other
     two, so both are kept as auxiliary columns (weight 0) and documented.
  3. Standardize, save in the contract format.
  4. Run the domain ML (trend fits, naive baselines, Random Forest on lags,
     K-means model selection, extreme years).
"""
import json

import pandas as pd

import config
from common import io, plotting, prep
from common.contract import save_domain
from common.models import run_domain_models

OUT = config.OUTPUTS / "demographics"


def main():
    log = prep.CleaningLog()
    raw = {
        "death_rate": io.load_worldbank("SP.DYN.CDRT.IN"),
        "birth_rate": io.load_worldbank("SP.DYN.CBRT.IN"),
        "life_expectancy": io.load_worldbank("SP.DYN.LE00.IN"),
    }
    cleaned = pd.DataFrame({n: prep.clean_series(s, n, log) for n, s in raw.items()})

    OUT.mkdir(parents=True, exist_ok=True)
    cleaned.corr().to_csv(OUT / "correlations.csv")

    indicators = [
        prep.Indicator("death_rate", orientation=1, weight=1.0, projection="trend"),
        # auxiliary: cleaned and saved, but weight 0 so they do not enter the score
        prep.Indicator("birth_rate", orientation=1, weight=0.0, projection="trend"),
        prep.Indicator("life_expectancy", orientation=-1, weight=0.0, projection="trend"),
    ]
    table, meta = prep.build_domain("mortality", cleaned, indicators)
    save_domain("mortality", table, meta)

    summary = {"correlations": cleaned.corr().round(3).to_dict(),
               "mortality": run_domain_models("mortality", table, meta, OUT)}
    log.frame().to_csv(OUT / "cleaning_log.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plotting.new_axes("Crude death rate (per 1,000 people)")
    ax.plot(cleaned.index, cleaned["death_rate"], color=plotting.DOMAIN_COLOR["mortality"], lw=1.8)
    plotting.finish(fig, ax, OUT / "death_rate.png", legend=False)

    fig, ax = plotting.new_axes("Standardized value (higher = more stress)")
    for n, c in (("death_rate", plotting.PALETTE["blue"]), ("birth_rate", plotting.PALETTE["sky"]),
                 ("life_expectancy", plotting.PALETTE["grey"])):
        ax.plot(table.index, table[f"{n}_z"], lw=1.4, color=c, label=n + (" (not in score)" if n != "death_rate" else ""))
    plotting.finish(fig, ax, OUT / "demographic_indicators.png")

    r = cleaned.corr().loc["life_expectancy"]
    print(f"[demographics] done. life expectancy vs birth rate r={r['birth_rate']:.2f}, "
          f"vs death rate r={r['death_rate']:.2f}")
    print(f"[demographics] wrote data/processed/mortality.csv; results in {OUT}")


if __name__ == "__main__":
    main()
