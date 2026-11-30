"""Tests for tools/adopt.py using messy teammate files in a temporary folder."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
YEARS = np.arange(1959, 2025)
RNG = np.random.default_rng(1)


@pytest.fixture()
def env(tmp_path):
    e = {**os.environ, "EOW_DATA_DIR": str(tmp_path / "data"), "EOW_OUTPUT_DIR": str(tmp_path / "outputs")}
    return tmp_path, e


def run(env, *args):
    tmp, e = env
    r = subprocess.run([sys.executable, "-m", "tools.adopt", *map(str, args)], cwd=ROOT, env=e,
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def processed(env, d):
    tmp, _ = env
    return (pd.read_csv(tmp / "data" / "processed" / f"{d}.csv", index_col="year"),
            json.loads((tmp / "data" / "processed" / f"{d}_meta.json").read_text()))


def test_messy_climate_file_with_flip(env):
    tmp, _ = env
    n = len(YEARS)
    df = pd.DataFrame({"Year": YEARS, "Temp Anomaly": np.linspace(0, 1.2, n) + RNG.normal(0, .05, n),
                       "Sea Ice (Mkm2)": np.linspace(12, 9, n) + RNG.normal(0, .1, n)})
    df = df[df.Year != 1990]                      # a gap
    df.loc[df.Year == 2000, "Temp Anomaly"] = np.nan
    f = tmp / "climate_theirs.csv"
    df.to_csv(f, index=False)
    code, out = run(env, "convert", "--domain", "climate", "--file", f, "--flip", "sea_ice_mkm2")
    assert code == 0, out
    t, meta = processed(env, "climate")
    assert list(t.index) == list(range(1959, 2025))
    assert meta["indicators"][1]["orientation"] == -1
    assert t["sea_ice_mkm2_z"].corr(pd.Series(t.index, index=t.index)) > 0.9
    assert (tmp / "outputs" / "adopted" / "climate" / "ADOPTION_REPORT.md").exists()
    assert (tmp / "data" / "submissions" / "climate" / "climate_theirs.csv").exists()


def test_monthly_needs_agg_then_works(env):
    tmp, _ = env
    dates = pd.date_range("1959-01-01", "2024-12-01", freq="MS")
    df = pd.DataFrame({"date": dates.strftime("%d/%m/%Y"),
                       "death_rate": np.linspace(10, 7.5, len(dates)) + RNG.normal(0, .1, len(dates))})
    f = tmp / "mort.csv"
    df.to_csv(f, index=False)
    code, out = run(env, "convert", "--domain", "mortality", "--file", f)
    assert code == 1 and "--agg" in out
    code, out = run(env, "convert", "--domain", "mortality", "--file", f, "--agg", "mean", "--flip", "death_rate")
    assert code == 0, out
    t, _ = processed(env, "mortality")
    assert len(t) == 66


def test_score_only_pandemic(env):
    tmp, _ = env
    s = np.zeros(len(YEARS))
    s[YEARS == 2020], s[YEARS == 2021], s[YEARS == 2022] = 3, 4, 2
    f = tmp / "pand.csv"
    pd.DataFrame({"year": YEARS, "pandemic_burden": s}).to_csv(f, index=False)
    code, out = run(env, "convert", "--domain", "pandemic", "--file", f, "--score-only", "pandemic_burden")
    assert code == 0, out
    t, meta = processed(env, "pandemic")
    assert int(t["score"].idxmax()) == 2021
    assert meta["indicators"][0]["projection"] == "min"


def test_too_short_coverage_is_refused_with_advice(env):
    tmp, _ = env
    f = tmp / "short.csv"
    pd.DataFrame({"year": range(1990, 2025), "x": np.arange(35.0)}).to_csv(f, index=False)
    code, out = run(env, "convert", "--domain", "disasters", "--file", f)
    assert code == 1 and "Cannot continue" in out


def test_name_collision_is_renamed(env):
    tmp, _ = env
    f = tmp / "c.csv"
    pd.DataFrame({"year": YEARS, "score": np.linspace(0, 5, len(YEARS)) + RNG.normal(0, .1, len(YEARS))}).to_csv(f, index=False)
    code, out = run(env, "convert", "--domain", "disasters", "--file", f, "--indicators", "score")
    assert code == 0, out
    t, _ = processed(env, "disasters")
    assert "submitted_score_z" in t.columns


def test_install_compliant_then_status(env):
    tmp, e = env
    # build a compliant file by converting once, then reinstall it into a fresh data dir
    f = tmp / "a.csv"
    pd.DataFrame({"year": YEARS, "co2": np.linspace(315, 420, len(YEARS))}).to_csv(f, index=False)
    assert run(env, "convert", "--domain", "climate", "--file", f, "--no-models")[0] == 0
    src = tmp / "data" / "processed"
    env2 = (tmp, {**e, "EOW_DATA_DIR": str(tmp / "data2")})
    code, out = run(env2, "install", "--domain", "climate", "--file", src / "climate.csv")
    assert code == 0, out
    code, out = run(env2, "status")
    assert code == 1 and "MISSING" in out and "climate" in out


def test_inspect_suggests_command(env):
    tmp, _ = env
    f = tmp / "i.csv"
    pd.DataFrame({"Year": YEARS, "a": np.arange(66.0), "b": RNG.normal(size=66)}).to_csv(f, index=False)
    code, out = run(env, "inspect", f)
    assert code == 0 and "tools.adopt convert" in out
