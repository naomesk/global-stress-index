"""INTEGRATOR - combine the four domain modules into the Global Stress Index.

Run:  python -m integration.combine

Reads   data/processed/{climate,mortality,disasters,pandemic}.csv  + *_meta.json
Writes  outputs/combined/   index.csv, kmeans_selection.csv, periods.csv,
                            label_spreading_confusion.csv, scenarios.csv,
                            scenario_summary.csv, test_errors.csv,
                            rf_importance.csv, results_summary.json, fig1..fig5

What it does (matches the Methodology section of the report)
  1. Index = mean of the four standardized domain scores, rescaled to 0-100.
  2. K-means (k = 3) on the index -> calm / stressed / crisis periods.
  3. Label spreading: keep the 20% most typical years of each period as known
     labels, hide the rest, and predict them from the four domain scores.
  4. Scenarios to 2100: extend every indicator with the linear trend of its
     last 20 years (climate slopes x 0.5 / 1.0 / 1.5, others floored at their
     historical minimum, no new pandemic), rebuild the index, find the first
     crisis-level year.
  5. Evaluation on 2016-2024: trend fits, Random Forest on lags, naive guesses,
     with and without the pandemic domain.
"""
import json
import math

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.semi_supervised import LabelSpreading

import config
from common import plotting
from common.contract import load_domain, validate
from common.models import (class_metrics, classifiers, confusion_frame, cv_classify, kmeans_selection,
                           lag_matrix, rf_lag_eval, trend_and_naive_eval)

OUT = config.OUTPUTS / "combined"


# ----------------------------------------------------------------- loading
def load_all():
    tables, metas = {}, {}
    for d in config.DOMAINS:
        validate(d)                     # stop early with a clear message
        tables[d], metas[d] = load_domain(d)
    flags = {d: bool(metas[d].get("data_is_stub", False)) for d in metas}
    if any(flags.values()) and not all(flags.values()):
        stub = [d for d, v in flags.items() if v]
        raise SystemExit(f"Mixed data: {stub} were built from stub data, the rest from real data. "
                         "Re-run those modules on real downloads (python make_stub_data.py --clean first).")
    return tables, metas


def domain_sources(metas: dict) -> pd.DataFrame:
    """Where each domain file came from, and whether it is final."""
    rows = []
    for d in config.DOMAINS:
        m = metas[d]
        if m.get("source"):
            src, final = f"teammate submission, converted from {m['source'].get('file', '?')}", True
        elif m.get("submitted"):
            src, final = "teammate submission (installed as sent)", True
        elif d in config.INTEGRATOR_DOMAINS:
            src, final = "integrator's module", True
        else:
            src, final = "reference run of the shared module code", False
        rows.append({"domain": d, "owner": config.DOMAIN_OWNERS.get(d, ""), "source": src,
                     "final": final, "data_is_stub": bool(m.get("data_is_stub", False)),
                     "indicators": ", ".join(i["name"] for i in m["indicators"] if not i["aux"])})
    return pd.DataFrame(rows)


def write_status(sources: pd.DataFrame, summary: dict):
    done = int(sources.final.sum())
    lines = ["# Integration status", "",
             f"{done} of {len(sources)} domains are final. Results in this folder are "
             + ("final." if done == len(sources) else
                "complete but PROVISIONAL: the domains marked 'no' below come from a reference run of the "
                "shared module code, not from their owner's submission."), "",
             "| Domain | Owner | Source | Final | Stub data | Indicators in the score |",
             "|---|---|---|---|---|---|"]
    for r in sources.itertuples():
        lines.append(f"| {r.domain} | {r.owner} | {r.source} | {'yes' if r.final else 'no'} | "
                     f"{'yes' if r.data_is_stub else 'no'} | {r.indicators} |")
    lines += ["", "## Still to do", ""]
    todo = [f"- [ ] Install the {r.owner.lower()}'s {r.domain} files: `python -m tools.adopt inspect ...`, "
            f"then `install` or `convert` (see docs/guide.html, section 3)." for r in sources.itertuples()
            if not r.final]
    if sources.data_is_stub.any():
        todo.append("- [ ] Re-run on real data: `python make_stub_data.py --clean`, then the modules.")
    todo += ["- [ ] Run `python -m integration.combine` again and compare `results_summary.json` with the report.",
             "- [ ] Copy every changed number into the report (docs/guide.html, section 5), then rebuild "
             "the web page with `python -m tools.build_report_page <report.docx>`."]
    lines += todo
    lines += ["", f"Index peak year: {summary['index_peak_year']}. Periods: {summary['period_counts']}."]
    (OUT / "INTEGRATION_STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    sources.to_csv(OUT / "integration_status.csv", index=False)


def rescale(x: pd.Series, lo: float, hi: float) -> pd.Series:
    return 100.0 * (x - lo) / (hi - lo)


# ------------------------------------------------------------------- index
def build_index(tables: dict, domains=None):
    domains = domains or config.DOMAINS
    scores = pd.DataFrame({d: tables[d]["score"] for d in domains})
    raw = scores.mean(axis=1)
    lo, hi = raw.min(), raw.max()
    return scores, rescale(raw, lo, hi).rename("index"), (lo, hi)


# --------------------------------------------------------------- clustering
def make_periods(index: pd.Series, scores: pd.DataFrame):
    km = KMeans(n_clusters=config.KMEANS_K, n_init=20, random_state=config.SEED)
    km.fit(index.values.reshape(-1, 1))
    order = np.argsort(km.cluster_centers_.ravel())            # low -> high index
    rank = {int(old): new for new, old in enumerate(order)}    # 0 calm, 1 stressed, 2 crisis
    labels = pd.Series([rank[int(l)] for l in km.labels_], index=index.index, name="kmeans")
    centers = km.cluster_centers_.ravel()[order]

    # known labels: the most typical (closest to centre) years of each period
    known = pd.Series(-1, index=index.index, name="seed")
    for c in range(config.KMEANS_K):
        members = labels[labels == c].index
        n_keep = math.ceil(round(config.SEED_FRACTION * len(members), 6))
        closest = (index.loc[members] - centers[c]).abs().sort_values().index[:n_keep]
        known.loc[closest] = c

    ls = LabelSpreading(**config.LABEL_SPREADING)
    ls.fit(scores.values, known.values)
    spread = pd.Series(ls.transduction_, index=index.index, name="spreading")
    hidden = known == -1
    agree = float((spread[hidden] == labels[hidden]).mean())
    confusion = pd.crosstab(labels[hidden].map(dict(enumerate(config.PERIOD_NAMES))).rename("kmeans"),
                            spread[hidden].map(dict(enumerate(config.PERIOD_NAMES))).rename("spreading"))
    confusion = confusion.reindex(index=config.PERIOD_NAMES, columns=config.PERIOD_NAMES, fill_value=0)
    periods = pd.concat([index, labels, known.replace(-1, np.nan).rename("known_label"), spread], axis=1)
    periods.attrs["spreading_proba"] = ls.label_distributions_
    return periods, confusion, agree, int((~hidden).sum()), int(hidden.sum())


# ---------------------------------------------------------------- scenarios
def project_indicator(z: pd.Series, rule: str, multiplier: float) -> pd.Series:
    """Extend one standardized indicator from YEAR_END+1 to HORIZON_END."""
    last = int(z.index.max())
    future = np.arange(last + 1, config.HORIZON_END + 1)
    if rule == "min":                                   # no new pandemic
        return pd.Series(z.min(), index=future)
    window = z.loc[last - config.TREND_WINDOW + 1:last]
    slope, intercept = np.polyfit(window.index.values.astype(float), window.values, 1)
    m = multiplier if rule == "trend_scaled" else 1.0
    path = (slope * last + intercept) + m * slope * (future - last)
    if rule == "trend":                                  # not below the historical minimum
        path = np.maximum(path, z.min())
    return pd.Series(path, index=future)


def project_scores(tables, metas, multiplier: float) -> pd.DataFrame:
    out = {}
    for d in config.DOMAINS:
        parts = []
        for ind in metas[d]["indicators"]:
            if ind["aux"]:
                continue
            zf = project_indicator(tables[d][f"{ind['name']}_z"], ind["projection"], multiplier)
            parts.append(ind["weight"] * zf)
        raw = sum(parts)
        out[d] = (raw - metas[d]["score_mean"]) / metas[d]["score_std"]
    return pd.DataFrame(out)


def run_scenarios(tables, metas, index, bounds, periods):
    lo, hi = bounds
    # label spreading on the index value alone, trained on all historical K-means labels
    mu, sd = index.mean(), index.std(ddof=0)
    ls = LabelSpreading(**config.LABEL_SPREADING)
    ls.fit(((index - mu) / sd).values.reshape(-1, 1), periods["kmeans"].values)

    paths, rows = {}, []
    for name, mult in config.SCENARIOS.items():
        sc = project_scores(tables, metas, mult)
        proj = rescale(sc.mean(axis=1), lo, hi)
        labels = pd.Series(ls.predict(((proj - mu) / sd).values.reshape(-1, 1)), index=proj.index)
        crisis_years = labels.index[labels == 2]
        proj_peak = int(proj.idxmax())
        rows.append({
            "scenario": name, "climate_multiplier": mult,
            f"index_{config.HORIZON_END}": float(proj.iloc[-1]),
            "first_crisis_year": int(crisis_years[0]) if len(crisis_years) else None,
            "projected_peak_year": proj_peak,
            # True when the projection is still at its highest value in the last year,
            # i.e. there is no peak before the horizon.
            "no_peak_before_horizon": bool(proj_peak == config.HORIZON_END),
            "exceeds_historical_max": bool(proj.max() > index.max()),
        })
        paths[name] = proj
    return pd.DataFrame(rows), pd.DataFrame(paths)


# ----------------------------------------------------------- classification
def classify_periods(scores: pd.DataFrame, periods: pd.DataFrame, feat: pd.DataFrame):
    """Classification view of the periods, with confusion matrices and the lab metrics.

    a) label spreading on the hidden years (semi-supervised, 14 known years)
    b) KNN, SVM and Random Forest classify each year's period from its four domain
       scores, with stratified 5-fold cross-validation (supervised, all labels)
    c) the same classifiers forecast next year's period from the indicators of the
       previous two years, trained on 1961-2015 and tested on 2016-2024, against
       persistence (repeat last year's period) and the majority class
    """
    labels, names = [0, 1, 2], config.PERIOD_NAMES
    y = periods["kmeans"].values
    rows, cms = [], {}
    roc = {"Crisis vs other periods": {}, "Stressed vs other periods": {}}

    hidden = periods["known_label"].isna().values
    proba = periods.attrs["spreading_proba"]
    m = class_metrics(y[hidden], periods["spreading"].values[hidden], labels, proba[hidden])
    rows.append({"task": "Periods, hidden years (semi-supervised)", "model": "Label spreading", **m})
    cms["Label spreading (52 hidden years)"] = confusion_frame(y[hidden], periods["spreading"].values[hidden], labels, names)
    roc["Crisis vs other periods"]["Label spreading"] = (y[hidden] == 2, proba[hidden][:, 2])
    roc["Stressed vs other periods"]["Label spreading"] = (y[hidden] == 1, proba[hidden][:, 1])

    for name, (pred, pr) in cv_classify(scores.values, y, labels, folds=5).items():
        rows.append({"task": "Periods from domain scores (5-fold CV)", "model": name,
                     **class_metrics(y, pred, labels, pr)})
        cms[f"{name}, 5-fold CV"] = confusion_frame(y, pred, labels, names)
        roc["Crisis vs other periods"][name] = (y == 2, pr[:, 2])
        roc["Stressed vs other periods"][name] = (y == 1, pr[:, 1])

    data = lag_matrix(feat).join(periods["kmeans"].rename("y")).dropna()
    train, test = data.loc[:config.TRAIN_END], data.loc[config.TRAIN_END + 1:]
    X_cols = [c for c in data.columns if c != "y"]
    yt = test["y"].astype(int).values
    for name, model in classifiers().items():
        model.fit(train[X_cols], train["y"].astype(int))
        pred = model.predict(test[X_cols])
        pr = np.zeros((len(test), 3))
        pr[:, model.classes_.astype(int)] = model.predict_proba(test[X_cols])
        rows.append({"task": "Next year's period (test 2016-2024)", "model": name,
                     **class_metrics(yt, pred, labels, pr)})
        if name == "Random Forest":
            cms["Random Forest, next year (2016-2024)"] = confusion_frame(yt, pred, labels, names)
    persist = periods["kmeans"].shift(1).loc[test.index].astype(int).values
    rows.append({"task": "Next year's period (test 2016-2024)", "model": "Naive: last year's period",
                 **class_metrics(yt, persist, labels)})
    cms["Last year's period, next year (2016-2024)"] = confusion_frame(yt, persist, labels, names)
    majority = int(train["y"].mode().iloc[0])
    rows.append({"task": "Next year's period (test 2016-2024)", "model": "Naive: most common period",
                 **class_metrics(yt, np.full(len(yt), majority), labels)})

    table = pd.DataFrame(rows)
    long = pd.concat({k: v.stack() for k, v in cms.items()}, names=["panel", "true", "predicted"]).rename("count")
    return table, cms, roc, long


# --------------------------------------------------------------- evaluation
def evaluate(tables, metas, index, scores):
    feat = pd.concat(
        {ind["name"]: tables[d][f"{ind['name']}_z"] for d in config.DOMAINS
         for ind in metas[d]["indicators"] if not ind["aux"]}, axis=1)

    full_tab, _ = trend_and_naive_eval(index)
    full_tab.insert(0, "target", "Full index")
    rf_row, importance, _ = rf_lag_eval(index, feat)
    rf_tab = pd.DataFrame([rf_row]); rf_tab.insert(0, "target", "Full index")

    no_pan = [d for d in config.DOMAINS if d != "pandemic"]
    _, idx_np, _ = build_index(tables, no_pan)
    np_tab, _ = trend_and_naive_eval(idx_np)
    np_tab.insert(0, "target", "Without pandemic")

    table = pd.concat([full_tab, rf_tab, np_tab], ignore_index=True)
    # keep the report's row order: full index (trends, RF, naive) then without pandemic
    order = {"Linear trend": 0, "Quadratic trend": 1, "Cubic trend": 2,
             "Random Forest (lags)": 3, "Naive: last value": 4, "Naive: training mean": 5}
    table["_o"] = table["model"].map(order)
    table = table.sort_values(["target", "_o"], key=lambda c: c if c.name == "_o" else c.map(
        {"Full index": 0, "Without pandemic": 1}), ignore_index=True).drop(columns="_o")
    return table, importance, idx_np


# ------------------------------------------------------------------ figures
def make_figures(index, scores, periods, proj, summary_rows):
    # Figure 1: the index
    fig, ax = plotting.new_axes("Global Stress Index (0-100)")
    ax.plot(index.index, index.values, color="black", lw=1.6)
    peak = int(index.idxmax())
    ax.plot([peak], [index.max()], "o", color=plotting.PALETTE["red"], ms=6)
    left = peak < (config.YEAR_START + config.YEAR_END) / 2
    ax.annotate(f"peak {peak}", (peak, index.max()), textcoords="offset points",
                xytext=(8 if left else -8, -3), ha="left" if left else "right", fontsize=8)
    plotting.finish(fig, ax, OUT / "fig1_index.png", legend=False)

    # Figure 2: domain scores
    fig, ax = plotting.new_axes("Standardized stress score")
    for d in config.DOMAINS:
        ax.plot(scores.index, scores[d], color=plotting.DOMAIN_COLOR[d], lw=1.5, label=d.capitalize())
    plotting.finish(fig, ax, OUT / "fig2_domain_scores.png")

    # Figures 3 and 4: periods
    for col, fname, mark_seeds in (("kmeans", "fig3_kmeans_periods.png", False),
                                   ("spreading", "fig4_label_spreading.png", True)):
        fig, ax = plotting.new_axes("Global Stress Index (0-100)")
        ax.plot(index.index, index.values, color="#BBBBBB", lw=1.0, zorder=1)
        for c, name in enumerate(config.PERIOD_NAMES):
            color, marker = plotting.PERIOD_STYLE[name]
            sel = periods[col] == c
            ax.scatter(periods.index[sel], periods["index"][sel], color=color, marker=marker,
                       s=28, label=name.capitalize(), zorder=3)
        if mark_seeds:
            seeds = periods["known_label"].notna()
            ax.scatter(periods.index[seeds], periods["index"][seeds], s=110, facecolors="none",
                       edgecolors="black", linewidths=1.1, label="Known (seed) year", zorder=4)
        plotting.finish(fig, ax, OUT / fname)

    # Figure 5: scenarios
    fig, ax = plotting.new_axes("Global Stress Index (0-100)", figsize=(7.2, 3.8))
    ax.plot(index.index, index.values, color="black", lw=1.6, label="History")
    styles = {"optimistic": (plotting.PALETTE["blue"], "-"), "baseline": (plotting.PALETTE["orange"], "--"),
              "pessimistic": (plotting.PALETTE["red"], ":")}
    for name, (c, ls) in styles.items():
        ax.plot(proj.index, proj[name], color=c, ls=ls, lw=1.8, label=name.capitalize())
        ax.text(proj.index[-1] + 1, proj[name].iloc[-1], f"{proj[name].iloc[-1]:.0f}", color=c,
                fontsize=8, va="center")
    ax.set_xlim(right=config.HORIZON_END + 6)
    plotting.finish(fig, ax, OUT / "fig5_scenarios.png")


# --------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if config.is_stub():
        print("*" * 70 + "\n*  SYNTHETIC STUB DATA - numbers below are NOT real results.\n" + "*" * 70)

    tables, metas = load_all()
    scores, index, bounds = build_index(tables)
    scores.join(index).to_csv(OUT / "index.csv", index_label="year")

    ksel = kmeans_selection(index.values)
    ksel.to_csv(OUT / "kmeans_selection.csv", index=False)
    periods, confusion, agree, n_known, n_hidden = make_periods(index, scores)
    periods.to_csv(OUT / "periods.csv", index_label="year")
    confusion.to_csv(OUT / "label_spreading_confusion.csv")

    scen_summary, proj = run_scenarios(tables, metas, index, bounds, periods)
    scen_summary.to_csv(OUT / "scenario_summary.csv", index=False)
    proj.to_csv(OUT / "scenarios.csv", index_label="year")

    errors, importance, _ = evaluate(tables, metas, index, scores)
    feat = pd.concat({ind["name"]: tables[d][f"{ind['name']}_z"] for d in config.DOMAINS
                      for ind in metas[d]["indicators"] if not ind["aux"]}, axis=1)
    cls_table, cms, roc, cms_long = classify_periods(scores, periods, feat)
    cls_table.to_csv(OUT / "classification_metrics.csv", index=False)
    cms_long.to_csv(OUT / "confusion_matrices.csv")
    keep = ["Label spreading (52 hidden years)", "Random Forest, 5-fold CV",
            "Random Forest, next year (2016-2024)", "Last year's period, next year (2016-2024)"]
    plotting.confusion_grid({k: cms[k] for k in keep if k in cms}, OUT / "fig6_confusion_matrices.png")
    plotting.roc_plot(roc, OUT / "fig7_roc.png")
    errors.to_csv(OUT / "test_errors.csv", index=False)
    importance.rename("importance").head(10).to_csv(OUT / "rf_importance.csv", index_label="feature")

    make_figures(index, scores, periods, proj, scen_summary)

    counts = periods["kmeans"].map(dict(enumerate(config.PERIOD_NAMES))).value_counts()
    crisis_years = [int(y) for y in periods.index[periods["kmeans"] == 2]]
    summary = {
        "data_is_stub": config.is_stub(),
        "years": [config.YEAR_START, config.YEAR_END],
        "index_peak_year": int(index.idxmax()),
        "period_counts": {k: int(counts.get(k, 0)) for k in config.PERIOD_NAMES},
        "crisis_years": crisis_years,
        "label_spreading": {"known_years": n_known, "hidden_years": n_hidden,
                            "agreement_with_kmeans": agree},
        "scenarios": scen_summary.to_dict(orient="records"),
        "best_full_index_model": errors[errors.target == "Full index"].sort_values("MAE").iloc[0].to_dict(),
        "top_rf_features": importance.head(4).round(3).to_dict(),
        "classification": cls_table.round(4).to_dict(orient="records"),
    }
    sources = domain_sources(metas)
    summary["domain_sources"] = sources.set_index("domain")[["source", "final"]].to_dict(orient="index")
    summary["all_domains_final"] = bool(sources.final.all())
    (OUT / "results_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_status(sources, summary)

    print(f"Index peak year: {summary['index_peak_year']}")
    print(f"Periods: {summary['period_counts']}   crisis years: {crisis_years}")
    print(f"Label spreading: {n_known} known, {n_hidden} hidden, "
          f"agreement with K-means {agree:.0%}")
    print(scen_summary.to_string(index=False))
    print(cls_table[["task", "model", "accuracy", "f1", "roc_auc"]].round(2).to_string(index=False))
    if not summary["all_domains_final"]:
        prov = [d for d, v in summary["domain_sources"].items() if not v["final"]]
        print(f"\nPROVISIONAL: {prov} come from reference runs, not their owners' submissions. "
              "See INTEGRATION_STATUS.md.")
    print(f"\nAll tables and figures are in {OUT}")


if __name__ == "__main__":
    main()
