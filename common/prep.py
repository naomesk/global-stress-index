"""Cleaning and domain-building steps shared by all modules.

Every module follows the same recipe so the four domains can be combined:
  1. clean each raw series to one value per year for YEAR_START..YEAR_END
  2. standardize (z-score) and orient so that HIGHER = MORE STRESS
  3. combine the z-scores into one standardized domain score
  4. save the result in the contract format (see common/contract.py)
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

YEARS = pd.Index(range(config.YEAR_START, config.YEAR_END + 1), name="year")


@dataclass
class Indicator:
    """One column that enters a domain.

    orientation  +1 if a higher value means more stress, -1 if lower does.
    weight       weight on the z-score in the domain score (0 = auxiliary only).
    projection   how scenarios extend it past YEAR_END:
                   'trend'         linear trend of last TREND_WINDOW years, floored at its minimum
                   'trend_scaled'  same, with the slope multiplied by the scenario value (climate)
                   'min'           held at its historical minimum ("no new pandemic")
    """
    name: str
    orientation: int = 1
    weight: float = 1.0
    projection: str = "trend"

    @property
    def aux(self) -> bool:
        return self.weight == 0


@dataclass
class CleaningLog:
    rows: list = field(default_factory=list)

    def add(self, series: str, **counts):
        self.rows.append({"series": series, **counts})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows).fillna(0).astype({"series": str})


def clean_series(s: pd.Series, name: str, log: CleaningLog,
                 zero_fill: bool = False, max_edge_fill: int = 1) -> pd.Series:
    """One value per year for the study window.

    * zero_fill=True: missing years mean "nothing recorded" (EM-DAT) and become 0.
    * otherwise gaps inside the data are linearly interpolated, and at most
      `max_edge_fill` years at an edge are copied from the nearest year
      (World Bank starts in 1960, so 1959 repeats 1960). More than that is an
      error: extend the raw file instead of inventing data.
    """
    s = pd.to_numeric(s, errors="coerce").astype(float)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    observed = s.reindex(YEARS)

    if zero_fill:
        out = observed.fillna(0.0)
        log.add(name, observed=int(observed.notna().sum()), zero_filled=int(observed.isna().sum()))
        return out.rename(name)

    full = s.reindex(s.index.union(YEARS))
    interp = full.interpolate(method="index", limit_area="inside").reindex(YEARS)
    n_interp = int(interp.notna().sum() - observed.notna().sum())
    n_edge = int(interp.isna().sum())
    if n_edge > max_edge_fill:
        missing = list(interp.index[interp.isna()])
        raise ValueError(
            f"{name}: {n_edge} years at the edge of {config.YEAR_START}-{config.YEAR_END} "
            f"have no data ({missing[:5]}...). Use a raw file that covers them."
        )
    out = interp.ffill().bfill()
    log.add(name, observed=int(observed.notna().sum()), interpolated=n_interp, edge_filled=n_edge)
    return out.rename(name)


def per_million_log(deaths: pd.Series, population: pd.Series, name: str) -> pd.Series:
    """log(1 + deaths per million people): tames the few extreme years."""
    pop = population.reindex(deaths.index)
    return np.log1p(deaths / pop * 1e6).rename(name)


def standardize(s: pd.Series, orientation: int = 1) -> pd.Series:
    """z-score over the study window, oriented so higher = more stress."""
    sd = s.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        raise ValueError(f"{s.name}: standard deviation is 0, cannot standardize.")
    return orientation * (s - s.mean()) / sd


def build_domain(domain: str, cleaned: pd.DataFrame, indicators: list[Indicator],
                 weights: dict | None = None):
    """Return (table, meta) for one domain in the contract format.

    cleaned     DataFrame, one column per indicator name, indexed by year.
    weights     optional {indicator: weight} from a module-specific model (e.g. PCA).
                Overrides Indicator.weight.
    """
    if weights:
        for ind in indicators:
            ind.weight = float(weights[ind.name])
    out = pd.DataFrame(index=YEARS)
    for ind in indicators:
        out[ind.name] = cleaned[ind.name].reindex(YEARS)
    for ind in indicators:
        out[f"{ind.name}_z"] = standardize(out[ind.name], ind.orientation)

    raw_score = sum(ind.weight * out[f"{ind.name}_z"] for ind in indicators)
    mean, std = float(raw_score.mean()), float(raw_score.std(ddof=0))
    out["score"] = (raw_score - mean) / std

    meta = {
        "domain": domain,
        "year_start": config.YEAR_START,
        "year_end": config.YEAR_END,
        "indicators": [
            {"name": i.name, "orientation": i.orientation, "weight": i.weight,
             "projection": i.projection, "aux": i.aux,
             "mean": float(out[i.name].mean()), "std": float(out[i.name].std(ddof=0))}
            for i in indicators
        ],
        "score_mean": mean,
        "score_std": std,
        "data_is_stub": config.is_stub(),
    }
    return out, meta
