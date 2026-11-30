"""The hand-off format between members and the integrator.

Each domain produces two files in data/processed/:

  <domain>.csv        year, <indicator>, <indicator>_z, ..., score
  <domain>_meta.json  indicator weights, orientation, projection rule, score mean/std

Rules checked by validate():
  * exactly one row per year, YEAR_START..YEAR_END, no gaps, no NaN
  * every indicator in the meta has a raw column and a *_z column
  * *_z columns are standardized (mean 0, std 1)  -> higher = more stress
  * score is standardized (mean 0, std 1)

Check your own files before sending them:
    python -m common.contract data/processed/climate.csv
"""
import json
import sys

import numpy as np
import pandas as pd

import config


def save_domain(domain: str, table: pd.DataFrame, meta: dict):
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.PROCESSED / f"{domain}.csv", index_label="year")
    with open(config.PROCESSED / f"{domain}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    validate(domain)


def load_domain(domain: str):
    table = pd.read_csv(config.PROCESSED / f"{domain}.csv", index_col="year")
    with open(config.PROCESSED / f"{domain}_meta.json") as f:
        meta = json.load(f)
    return table, meta


def validate(domain: str, tol: float = 1e-6) -> None:
    """Raise ValueError listing every problem found."""
    problems = []
    try:
        table, meta = load_domain(domain)
    except FileNotFoundError as e:
        raise ValueError(f"{domain}: missing file {e.filename}") from e

    expected = list(range(config.YEAR_START, config.YEAR_END + 1))
    if list(table.index) != expected:
        problems.append(f"years must be {expected[0]}..{expected[-1]} with no gaps")
    if table.isna().any().any():
        bad = table.columns[table.isna().any()].tolist()
        problems.append(f"NaN values in {bad}")
    if meta.get("domain") != domain:
        problems.append(f"meta says domain={meta.get('domain')!r}")
    if not meta.get("indicators"):
        problems.append("meta has no indicators")

    scored = [i for i in meta.get("indicators", []) if not i["aux"]]
    if not scored:
        problems.append("no indicator has weight > 0")
    for ind in meta.get("indicators", []):
        for col in (ind["name"], f"{ind['name']}_z"):
            if col not in table.columns:
                problems.append(f"missing column {col}")
        zc = f"{ind['name']}_z"
        if zc in table.columns and table[zc].notna().all():
            if abs(table[zc].mean()) > 1e-6 or abs(table[zc].std(ddof=0) - 1) > 1e-6:
                problems.append(f"{zc} is not standardized (mean 0, std 1)")
        if ind["projection"] not in ("trend", "trend_scaled", "min"):
            problems.append(f"{ind['name']}: unknown projection {ind['projection']!r}")
    if "score" not in table.columns:
        problems.append("missing column score")
    elif table["score"].notna().all():
        if abs(table["score"].mean()) > 1e-6 or abs(table["score"].std(ddof=0) - 1) > 1e-6:
            problems.append("score is not standardized (mean 0, std 1)")
        # The score must be reproducible from the z columns and the meta.
        if scored and all(f"{i['name']}_z" in table.columns for i in scored):
            raw = sum(i["weight"] * table[f"{i['name']}_z"] for i in scored)
            rebuilt = (raw - meta["score_mean"]) / meta["score_std"]
            if not np.allclose(rebuilt, table["score"], atol=1e-6):
                problems.append("score cannot be rebuilt from weights, score_mean and score_std")
    if problems:
        raise ValueError(f"{domain}: " + "; ".join(problems))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m common.contract data/processed/<domain>.csv [...]")
    failed = False
    for arg in sys.argv[1:]:
        name = arg.replace("\\", "/").split("/")[-1].replace(".csv", "").replace("_meta.json", "")
        try:
            validate(name)
            print(f"OK    {name}")
        except ValueError as e:
            failed = True
            print(f"FAIL  {e}")
    sys.exit(1 if failed else 0)
