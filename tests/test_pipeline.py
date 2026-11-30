"""Tests. Run from the project root:  python -m pytest -q

The end-to-end test builds synthetic stub data in a temporary folder, runs the
three modules and the combiner, and checks the hand-off contract and the key
invariants. It never touches your own data/ or outputs/ folders.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("eow")
    env = {**os.environ, "EOW_DATA_DIR": str(tmp / "data"), "EOW_OUTPUT_DIR": str(tmp / "outputs")}
    for cmd in (["make_stub_data.py"], ["-m", "disasters_pandemics.module"], ["-m", "common.reference_modules.climate"],
                ["-m", "common.reference_modules.demographics"], ["-m", "integration.combine"]):
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"{cmd} failed:\n{r.stdout}\n{r.stderr}"
    return tmp


DOMAINS = ["climate", "mortality", "disasters", "pandemic"]


@pytest.mark.parametrize("domain", DOMAINS)
def test_domain_files_follow_contract(run_dir, domain):
    t = pd.read_csv(run_dir / "data" / "processed" / f"{domain}.csv", index_col="year")
    meta = json.loads((run_dir / "data" / "processed" / f"{domain}_meta.json").read_text())
    assert list(t.index) == list(range(1959, 2025))
    assert not t.isna().any().any()
    assert abs(t["score"].mean()) < 1e-9 and abs(t["score"].std(ddof=0) - 1) < 1e-9
    assert meta["domain"] == domain


def test_climate_pca_weights_are_all_positive(run_dir):
    meta = json.loads((run_dir / "data" / "processed" / "climate_meta.json").read_text())
    assert all(i["weight"] > 0 for i in meta["indicators"])


def test_birth_rate_is_auxiliary_only(run_dir):
    meta = json.loads((run_dir / "data" / "processed" / "mortality_meta.json").read_text())
    aux = {i["name"] for i in meta["indicators"] if i["aux"]}
    assert aux == {"birth_rate", "life_expectancy"}


def test_pandemic_is_zero_before_2020(run_dir):
    t = pd.read_csv(run_dir / "data" / "processed" / "pandemic.csv", index_col="year")
    assert (t.loc[:2019, "covid_deaths_pm_log"] == 0).all()
    assert t.loc[2020:, "covid_deaths_pm_log"].max() > 0


def test_index_is_scaled_0_to_100(run_dir):
    idx = pd.read_csv(run_dir / "outputs" / "combined" / "index.csv", index_col="year")["index"]
    assert idx.min() == pytest.approx(0) and idx.max() == pytest.approx(100)


def test_label_spreading_seed_counts(run_dir):
    s = json.loads((run_dir / "outputs" / "combined" / "results_summary.json").read_text())
    ls = s["label_spreading"]
    assert ls["known_years"] + ls["hidden_years"] == 66
    assert 0 <= ls["agreement_with_kmeans"] <= 1
    assert sum(s["period_counts"].values()) == 66


def test_scenarios_are_ordered(run_dir):
    sc = pd.read_csv(run_dir / "outputs" / "combined" / "scenarios.csv", index_col="year")
    assert (sc["optimistic"] <= sc["baseline"] + 1e-9).all()
    assert (sc["baseline"] <= sc["pessimistic"] + 1e-9).all()
    assert sc.index.min() == 2025 and sc.index.max() == 2100


def test_test_errors_table_has_all_models(run_dir):
    e = pd.read_csv(run_dir / "outputs" / "combined" / "test_errors.csv")
    assert set(e[e.target == "Full index"].model) == {
        "Linear trend", "Quadratic trend", "Cubic trend", "Random Forest (lags)",
        "Naive: last value", "Naive: training mean"}
    assert len(e[e.target == "Without pandemic"]) == 5


# ---------------------------------------------------------- unit tests
def test_clean_series_interpolates_and_logs():
    from common import prep
    log = prep.CleaningLog()
    s = pd.Series({y: float(y) for y in range(1959, 2025) if y != 1990})
    out = prep.clean_series(s, "x", log)
    assert out.loc[1990] == pytest.approx(1990.0)
    assert log.frame().loc[0, "interpolated"] == 1


def test_clean_series_edge_fill_limit():
    from common import prep
    log = prep.CleaningLog()
    ok = pd.Series({y: 1.0 for y in range(1960, 2025)})      # 1959 missing: allowed (World Bank)
    assert prep.clean_series(ok, "wb", log).loc[1959] == 1.0
    short = pd.Series({y: 1.0 for y in range(1959, 2020)})   # 2020-2024 missing: refuse
    with pytest.raises(ValueError):
        prep.clean_series(short, "short", log)


def test_zero_fill_for_emdat_blanks():
    from common import prep
    log = prep.CleaningLog()
    out = prep.clean_series(pd.Series({1960: 5.0}), "d", log, zero_fill=True)
    assert out.loc[1959] == 0 and out.loc[1960] == 5


def test_project_indicator_rules():
    import config
    from integration.combine import project_indicator
    years = range(1959, 2025)
    z = pd.Series(np.linspace(-1, 1, len(years)), index=pd.Index(list(years), name="year"))
    base = project_indicator(z, "trend_scaled", 1.0)
    half = project_indicator(z, "trend_scaled", 0.5)
    assert base.index.min() == 2025 and base.index.max() == config.HORIZON_END
    assert (half.iloc[-1] - z.iloc[-1]) == pytest.approx(0.5 * (base.iloc[-1] - z.iloc[-1]), rel=0.05)
    falling = pd.Series(np.linspace(1, -1, len(years)), index=z.index)
    assert project_indicator(falling, "trend", 1.0).min() >= falling.min() - 1e-12   # floored
    assert (project_indicator(falling, "min", 1.0) == falling.min()).all()


def test_contract_rejects_a_bad_file(tmp_path, monkeypatch):
    import config
    from common import contract
    monkeypatch.setattr(config, "PROCESSED", tmp_path)
    pd.DataFrame({"year": [1959, 1960], "score": [0.0, 1.0]}).to_csv(tmp_path / "bad.csv", index=False)
    (tmp_path / "bad_meta.json").write_text(json.dumps({"domain": "bad", "indicators": []}))
    with pytest.raises(ValueError):
        contract.validate("bad")


# ---------------------------------------------------- disasters and pandemic module
def test_dp_module_runs_all_three_method_families(run_dir):
    out = run_dir / "outputs" / "disasters_pandemics"
    s = json.loads((out / "summary.json").read_text())
    # supervised
    assert {"disasters", "pandemic"} <= set(s)
    assert isinstance(s["event_mix"], dict) and len(s["event_mix"]["errors"]) == 4
    # unsupervised
    assert set(s["kmeans"]["counts"]) == {"ordinary", "major disaster", "pandemic"}
    assert sum(s["kmeans"]["counts"].values()) == 66
    assert s["anomalies"]["isolation_forest"]
    # semi-supervised: seeds from every cluster, two feature sets, two methods
    assert all(v >= 1 for v in s["semi_supervised"]["seed_counts"].values())
    for fs in ("indicators", "type_profile"):
        for m in ("label_spreading", "self_training"):
            r = s["semi_supervised"][fs][m]
            assert r["hidden"] == 66 - len(s["semi_supervised"]["seeds"])
            assert 0 <= r["share"] <= 1
    for f in ("fig_dp1_deaths_by_type.png", "fig_dp2_clusters.png", "fig_dp3_anomalies.png",
              "fig_dp4_semi_supervised.png", "fig_dp5_event_mix_test.png", "years_clusters_anomalies_semi.csv"):
        assert (out / f).exists(), f


def test_epidemics_are_not_counted_as_disasters(tmp_path):
    sys.path.insert(0, str(ROOT))
    from common import io
    df = pd.DataFrame({"Start Year": [2000, 2000, 2000], "Disaster Group": ["Natural"] * 3,
                       "Disaster Subgroup": ["Hydrological", "Biological", "Geophysical"],
                       "Disaster Type": ["Flood", "Epidemic", "Earthquake"], "Total Deaths": [10, 500, None]})
    ev = io.emdat_natural_events(df)
    assert ev.deaths.sum() == 10 and set(ev.group) == {"flood", "geophysical"}


def test_integration_status_written(run_dir):
    out = run_dir / "outputs" / "combined"
    s = json.loads((out / "results_summary.json").read_text())
    assert set(s["domain_sources"]) == set(DOMAINS)
    assert s["domain_sources"]["disasters"]["final"] and not s["domain_sources"]["climate"]["final"]
    assert "PROVISIONAL" in (out / "INTEGRATION_STATUS.md").read_text()


def test_owid_disaster_file_gives_totals_and_types(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT))
    import config
    from common import io
    folder = tmp_path / "disasters"
    folder.mkdir()
    pd.DataFrame({"Entity": ["World", "World", "Chad"], "Code": ["OWID_WRL", "OWID_WRL", "TCD"],
                  "Year": [2000, 2001, 2000], "Droughts": [5, None, 1], "Earthquakes": [10, 2, 0],
                  "Floods": [1, 1, 0], "Storms": [0, 3, 0], "Wildfires": [0, 1, 0],
                  "All disasters": [16, 7, 1]}).to_csv(folder / "annual-deaths-from-all-natural-disasters.csv", index=False)
    monkeypatch.setattr(config, "RAW", tmp_path)
    assert io.load_disaster_deaths().to_dict() == {2000: 16, 2001: 7}
    t = io.load_disaster_deaths_by_type()
    assert t.loc[2000, "drought"] == 5 and t.loc[2001, "storm"] == 3 and t.loc[2001, "other"] == 1
    assert io.load_disaster_event_counts() is None


def test_class_metrics_match_hand_computation():
    sys.path.insert(0, str(ROOT))
    from common.models import class_metrics
    y = [0, 0, 1, 1]
    p = [0, 1, 1, 1]
    m = class_metrics(y, p, [0, 1], proba=[[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9]])
    assert m["accuracy"] == 0.75
    assert abs(m["precision"] - (1.0 + 2 / 3) / 2) < 1e-9      # class 0: 1/1, class 1: 2/3
    assert abs(m["recall"] - (0.5 + 1.0) / 2) < 1e-9
    assert abs(m["specificity"] - (1.0 + 0.5) / 2) < 1e-9      # TN/(TN+FP) per class
    assert m["roc_auc"] == 1.0


def test_classification_outputs(run_dir):
    comb = pd.read_csv(run_dir / "outputs" / "combined" / "classification_metrics.csv")
    assert {"Label spreading", "KNN (k = 5)", "SVM (RBF kernel)", "Random Forest"} <= set(comb.model)
    assert comb.accuracy.between(0, 1).all()
    dp = pd.read_csv(run_dir / "outputs" / "disasters_pandemics" / "classification_metrics.csv")
    assert {"Label spreading", "Self-training", "Isolation Forest"} <= set(dp.model)
    for f in ("combined/fig6_confusion_matrices.png", "combined/fig7_roc.png",
              "disasters_pandemics/fig_dp6_confusion_matrices.png"):
        assert (run_dir / "outputs" / f).exists(), f
