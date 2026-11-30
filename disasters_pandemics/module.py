"""MODULE 1 - disasters and pandemic (owner: the integrator).

Run:  python -m disasters_pandemics.module

Reads   data/raw/owid-co2-data.csv      (world population)
        data/raw/disasters/annual-deaths-from-all-natural-disasters.csv  (OWID, deaths by type)
        data/raw/disasters/*.xlsx       (optional EM-DAT export: event counts for the event-mix model)
        data/raw/covid/owid-covid-data.csv
Writes  data/processed/disasters.csv, disasters_meta.json
        data/processed/pandemic.csv,  pandemic_meta.json
        outputs/disasters_pandemics/    (tables, figures, summary.json)

Steps
  1. Clean. A blank means 'no recorded deaths' -> 0. Epidemics are not part of
     disasters (they belong to the pandemic domain). COVID-19 is 0 before 2020.
  2. Deaths / world population x 1e6, then log(1 + x), because a few extreme
     years otherwise dominate. Skewness before and after is logged.
  3. Standardize (higher = more stress) and save in the shared hand-off format.
  4. Machine learning on the two domains
     Supervised      a) forecast each domain score on 2016-2024 from 1959-2015:
                        linear/quadratic/cubic trends, Random Forest on lags 1-2,
                        two naive baselines (shared with every module)
                     b) event-mix model: Random Forest and linear regression explain
                        a year's disaster deaths from how many events of each type
                        were reported (same time split, same naive baselines)
     Unsupervised    c) K-means on (disaster score, pandemic score): k chosen with the
                        elbow and silhouette; clusters named ordinary / major disaster /
                        pandemic from their centres
                     d) Isolation Forest flags unusual years, compared with a |z| > 2 rule
     Semi-supervised e) keep only the 20% most typical years of each K-means cluster as
                        known labels; label spreading and self-training (logistic
                        regression) label the other years, once from the two death-rate
                        indicators and once from the disaster-type profile alone
"""
import json
import math

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

import config
from common import io, plotting, prep
from common.contract import save_domain
from common.models import (class_metrics, confusion_frame, cv_classify, kmeans_selection, mae, rmse,
                           run_domain_models)

OUT = config.OUTPUTS / "disasters_pandemics"
YEARS = range(config.YEAR_START, config.YEAR_END + 1)
CLUSTER_NAMES = ["ordinary", "major disaster", "pandemic"]
CLUSTER_STYLE = {"ordinary": (plotting.PALETTE["green"], "o"),
                 "major disaster": (plotting.PALETTE["orange"], "s"),
                 "pandemic": (plotting.PALETTE["purple"], "^")}
GROUP_COLOR = dict(zip(io.DISASTER_GROUPS, ["#E69F00", "#6E6E6E", "#0072B2", "#56B4E9", "#D55E00", "#CC79A7"]))
GROUP_LABEL = {"drought": "Drought", "geophysical": "Earthquake / volcano", "flood": "Flood / landslide",
               "storm": "Storm", "extreme_temperature": "Extreme temperature", "other": "Other"}


# --------------------------------------------------------------- features
def type_tables(deaths_by_type, counts, population):
    """Yearly deaths per million (log 1 + x) per disaster type group, and event counts (or None)."""
    profile = None
    if deaths_by_type is not None:
        d = deaths_by_type.reindex(index=YEARS, columns=io.DISASTER_GROUPS).fillna(0.0)
        profile = np.log1p(d.div(population.reindex(YEARS), axis=0) * 1e6)
        profile.index.name = "year"
    if counts is not None:
        counts = counts.reindex(index=YEARS, columns=io.DISASTER_GROUPS).fillna(0.0)
        counts.index.name = "year"
    return profile, counts


# -------------------------------------------------------------- supervised
def event_mix_model(counts: pd.DataFrame, target: pd.Series):
    """Explain log disaster deaths per million from log(1 + event count) per type.

    Trained on years <= TRAIN_END, tested on the later years, never shuffled.
    """
    X = np.log1p(counts)
    tr, te = X.index <= config.TRAIN_END, X.index > config.TRAIN_END
    y_tr, y_te = target[tr], target[te]
    preds = {}
    lin = LinearRegression().fit(X[tr], y_tr)
    preds["Linear regression (event mix)"] = lin.predict(X[te])
    rf = RandomForestRegressor(n_estimators=config.RF_TREES, random_state=config.SEED, n_jobs=1).fit(X[tr], y_tr)
    preds["Random Forest (event mix)"] = rf.predict(X[te])
    preds["Naive: last value"] = np.full(te.sum(), y_tr.iloc[-1])
    preds["Naive: training mean"] = np.full(te.sum(), y_tr.mean())
    errors = pd.DataFrame([{"model": m, "MAE": mae(y_te, p), "RMSE": rmse(y_te, p)} for m, p in preds.items()])
    importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    pred_table = pd.DataFrame(preds, index=X.index[te]).assign(actual=y_te.values)
    coef = pd.Series(lin.coef_, index=X.columns)
    return errors, importance, pred_table, coef


# ------------------------------------------------------------ unsupervised
def name_clusters(centres: np.ndarray) -> dict:
    """Cluster index -> name. Highest pandemic centre = pandemic; of the rest,
    the lower disaster centre = ordinary, the higher = major disaster."""
    pand = int(np.argmax(centres[:, 1]))
    rest = sorted((i for i in range(len(centres)) if i != pand), key=lambda i: centres[i, 0])
    return {rest[0]: "ordinary", rest[-1]: "major disaster", pand: "pandemic"}


def cluster_years(scores: pd.DataFrame):
    km = KMeans(n_clusters=config.KMEANS_K, n_init=20, random_state=config.SEED).fit(scores.values)
    names = name_clusters(km.cluster_centers_)
    label = pd.Series([names[c] for c in km.labels_], index=scores.index, name="cluster")
    dist = np.linalg.norm(scores.values - km.cluster_centers_[km.labels_], axis=1)
    centres = pd.DataFrame(km.cluster_centers_, columns=scores.columns,
                           index=[names[i] for i in range(len(names))]).loc[CLUSTER_NAMES]
    return label, pd.Series(dist, index=scores.index, name="distance_to_centre"), centres


def anomalies(features: pd.DataFrame, scores: pd.DataFrame):
    iso = IsolationForest(n_estimators=300, contamination=0.1, random_state=config.SEED).fit(features)
    out = pd.DataFrame(index=features.index)
    out["isolation_score"] = -iso.score_samples(features)          # higher = more unusual
    out["isolation_forest"] = iso.predict(features) == -1
    out["z_rule"] = (scores.abs() > 2).any(axis=1)
    return out


# --------------------------------------------------------- semi-supervised
def pick_seeds(label: pd.Series, dist: pd.Series) -> list:
    seeds = []
    for name in CLUSTER_NAMES:
        members = label[label == name].index
        k = max(1, math.ceil(round(config.SEED_FRACTION * len(members), 6)))
        seeds += list(dist[members].nsmallest(k).index)
    return sorted(seeds)


def semi_supervised(features: pd.DataFrame, label: pd.Series, seeds: list):
    X = StandardScaler().fit_transform(features.values)
    code = {n: i for i, n in enumerate(CLUSTER_NAMES)}
    y = np.full(len(label), -1)
    is_seed = label.index.isin(seeds)
    y[is_seed] = label[is_seed].map(code).values
    ls = LabelSpreading(**config.LABEL_SPREADING).fit(X, y)
    st = SelfTrainingClassifier(LogisticRegression(max_iter=1000), threshold=0.75).fit(X, y)
    table = pd.DataFrame({"kmeans": label, "seed": is_seed,
                          "label_spreading": [CLUSTER_NAMES[i] for i in ls.transduction_],
                          "self_training": [CLUSTER_NAMES[i] for i in st.predict(X)]}, index=label.index)
    hidden = table[~table.seed]
    result = {}
    probas = {"label_spreading": ls.label_distributions_, "self_training": st.predict_proba(X)}
    y_true = label.map(code).values[~is_seed]
    for method in ("label_spreading", "self_training"):
        agree = int((hidden[method] == hidden.kmeans).sum())
        conf = pd.crosstab(hidden.kmeans, hidden[method]).reindex(index=CLUSTER_NAMES, columns=CLUSTER_NAMES,
                                                                fill_value=0)
        y_pred = table[method].map(code).values[~is_seed]
        result[method] = {"agree": agree, "hidden": len(hidden), "share": agree / len(hidden),
                          "confusion": conf,
                          "disagree_years": [int(t) for t in hidden.index[hidden[method] != hidden.kmeans]],
                          "metrics": class_metrics(y_true, y_pred, [0, 1, 2], probas[method][~is_seed])}
    return table, result


# ------------------------------------------------------------------ figures
def fig_types(deaths_pm: pd.DataFrame, path):
    """Share of disaster deaths by type, per decade (1959 is counted with the 1960s)."""
    decade = np.maximum((deaths_pm.index // 10) * 10, 1960)
    dec = deaths_pm.groupby(decade).sum()
    share = dec.div(dec.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    fig, ax = plotting.new_axes("Share of disaster deaths (%)", figsize=(7.2, 3.8))
    labels = ["1959-69" if d == 1960 else ("2020-24" if d == 2020 else f"{d}s") for d in share.index]
    bottom = np.zeros(len(share))
    for g in io.DISASTER_GROUPS:
        if share[g].max() < 0.5:
            continue
        ax.bar(labels, share[g], bottom=bottom, color=GROUP_COLOR[g], label=GROUP_LABEL[g],
               edgecolor="white", linewidth=1.5, width=0.7)
        bottom += share[g].values
    ax.set_xlabel("Decade")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    plotting.finish(fig, ax, path, legend=False)


def fig_clusters(scores, label, path):
    fig, axes = plotting.plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150, gridspec_kw={"width_ratios": [1, 1.6]})
    a, b = axes
    for name in CLUSTER_NAMES:
        c, m = CLUSTER_STYLE[name]
        s = scores[label == name]
        a.scatter(s.disasters, s.pandemic, color=c, marker=m, s=34, label=name.capitalize(),
                  edgecolor="white", linewidth=0.8, zorder=3)
        b.scatter(s.index, s.disasters, color=c, marker=m, s=30, edgecolor="white", linewidth=0.8, zorder=3)
    for t in scores.pandemic.nlargest(1).index.union(scores.index[label == "pandemic"][-1:]):
        a.annotate(str(t), (scores.disasters[t], scores.pandemic[t]), fontsize=7, xytext=(4, 3),
                   textcoords="offset points", color="#444444")
    for t in scores.disasters.nlargest(5).index:
        b.annotate(str(t), (t, scores.disasters[t]), fontsize=7, xytext=(5, 0), textcoords="offset points",
                   color="#444444", va="center")
    b.plot(scores.index, scores.disasters, color="#BBBBBB", lw=1, zorder=1)
    a.set_xlabel("Disaster score"); a.set_ylabel("Pandemic score")
    b.set_xlabel("Year"); b.set_ylabel("Disaster score")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#E3E3E3", linewidth=0.7); ax.set_axisbelow(True)
    a.legend(frameon=False, fontsize=8, loc="upper right")
    plotting.finish(fig, b, path, legend=False)


def fig_anomalies(scores, flags, path):
    fig, ax = plotting.new_axes("Standardized score (higher = more stress)")
    ax.plot(scores.index, scores.disasters, color=plotting.DOMAIN_COLOR["disasters"], lw=1.4, label="Disasters")
    ax.plot(scores.index, scores.pandemic, color=plotting.DOMAIN_COLOR["pandemic"], lw=1.4, label="Pandemic")
    ax.axhline(2, color="#999999", lw=0.8, ls="--")
    ax.text(config.YEAR_START, 2.08, "|z| = 2", fontsize=7, color="#666666")
    flagged = flags.index[flags.isolation_forest]
    top = scores.loc[flagged].max(axis=1)
    ax.scatter(flagged, top, s=90, facecolor="none", edgecolor="#222222", linewidth=1.3, zorder=4,
               label="Isolation Forest: unusual")
    for t in flagged:
        ax.annotate(str(t), (t, top[t]), fontsize=7, xytext=(0, 7), textcoords="offset points", ha="center")
    plotting.finish(fig, ax, path)


def fig_semi(scores, table, path):
    fig, axes = plotting.plt.subplots(2, 1, figsize=(7.2, 5.4), dpi=150, sharex=True)
    for ax, method, title in ((axes[0], "label_spreading", "Label spreading"),
                              (axes[1], "self_training", "Self-training (logistic regression)")):
        ax.plot(scores.index, scores.disasters, color="#CCCCCC", lw=1, zorder=1)
        for name in CLUSTER_NAMES:
            c, m = CLUSTER_STYLE[name]
            s = table.index[table[method] == name]
            ax.scatter(s, scores.disasters[s], color=c, marker=m, s=26, zorder=3, label=name.capitalize())
        seeds = table.index[table.seed]
        ax.scatter(seeds, scores.disasters[seeds], s=80, facecolor="none", edgecolor="#222222", lw=1.1,
                   zorder=4, label="Known (seed) year")
        wrong = table.index[(~table.seed) & (table[method] != table.kmeans)]
        ax.scatter(wrong, scores.disasters[wrong], marker="x", color="#222222", s=30, zorder=5,
                   label="Differs from K-means")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylabel("Disaster score")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E3E3E3", linewidth=0.7); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    axes[1].set_xlabel("Year")
    plotting.finish(fig, axes[1], path, legend=False)


def fig_event_mix(pred_table, path):
    fig, ax = plotting.new_axes("Disaster deaths per million, log(1 + x)", figsize=(7.2, 4.0))
    ax.plot(pred_table.index, pred_table.actual, color="#222222", lw=2, marker="o", ms=4, label="Actual")
    styles = {"Random Forest (event mix)": ("#0072B2", "-"), "Linear regression (event mix)": ("#E69F00", "-"),
              "Naive: last value": ("#6E6E6E", "--"), "Naive: training mean": ("#6E6E6E", ":")}
    for col, (c, ls) in styles.items():
        ax.plot(pred_table.index, pred_table[col], color=c, ls=ls, lw=1.5, label=col)
    ax.set_xticks(pred_table.index)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    plotting.finish(fig, ax, path, legend=False)


# --------------------------------------------------------------------- main
def main():
    log = prep.CleaningLog()
    population = prep.clean_series(io.load_world_population(), "population", log)

    # ------------------------------------------------------------ disasters
    deaths = prep.clean_series(io.load_disaster_deaths(), "disaster_deaths", log, zero_fill=True)
    per_million = deaths / population * 1e6
    log_pm = prep.per_million_log(deaths, population, "disaster_deaths_pm_log")
    skew = {"disasters_skew_per_million": float(per_million.skew()),
            "disasters_skew_after_log": float(log_pm.skew())}
    disasters, d_meta = prep.build_domain(
        "disasters", log_pm.to_frame(),
        [prep.Indicator("disaster_deaths_pm_log", orientation=1, weight=1.0, projection="trend")],
    )
    save_domain("disasters", disasters, d_meta)

    # ------------------------------------------------------------- pandemic
    covid = prep.clean_series(io.load_covid_deaths_world(), "covid_deaths", log, zero_fill=True)  # 0 before 2020
    covid_log_pm = prep.per_million_log(covid, population, "covid_deaths_pm_log")
    pandemic, p_meta = prep.build_domain(
        "pandemic", covid_log_pm.to_frame(),
        [prep.Indicator("covid_deaths_pm_log", orientation=1, weight=1.0, projection="min")],
    )
    save_domain("pandemic", pandemic, p_meta)

    OUT.mkdir(parents=True, exist_ok=True)
    log.frame().to_csv(OUT / "cleaning_log.csv", index=False)
    scores = pd.DataFrame({"disasters": disasters["score"], "pandemic": pandemic["score"]})
    profile, counts = type_tables(io.load_disaster_deaths_by_type(), io.load_disaster_event_counts(), population)
    summary = {"data_is_stub": config.is_stub(), "skewness": skew,
               "largest_disaster_years": {int(t): int(deaths[t]) for t in deaths.nlargest(5).index},
               "covid_deaths": {int(t): int(covid[t]) for t in covid.index if covid[t] > 0}}

    # ---------------------------------------------------- (a) forecasting
    forecast = []
    for name, table, meta in (("disasters", disasters, d_meta), ("pandemic", pandemic, p_meta)):
        summary[name] = run_domain_models(name, table, meta, OUT)
        forecast.append(pd.read_csv(OUT / f"{name}_test_errors.csv"))
    pd.concat(forecast).to_csv(OUT / "supervised_forecast_errors.csv", index=False)

    # ------------------------------------------------------ (b) event mix
    if counts is not None:
        errors, importance, pred_table, coef = event_mix_model(counts, log_pm)
        errors.to_csv(OUT / "supervised_event_mix_errors.csv", index=False)
        importance.rename("importance").to_csv(OUT / "supervised_event_mix_rf_importance.csv", index_label="type")
        coef.rename("coefficient").to_csv(OUT / "supervised_event_mix_linear_coefficients.csv", index_label="type")
        pred_table.to_csv(OUT / "supervised_event_mix_predictions.csv", index_label="year")
        counts.to_csv(OUT / "events_per_year_by_type.csv")
        fig_event_mix(pred_table, OUT / "fig_dp5_event_mix_test.png")
        summary["event_mix"] = {
            "errors": errors.round(4).to_dict(orient="records"),
            "rf_importance": importance.round(3).to_dict(),
            "events_reported": {int(t): int(counts.sum(axis=1)[t]) for t in (1960, 1980, 2000, 2020)},
        }
    else:
        summary["event_mix"] = ("skipped: needs an EM-DAT export in data/raw/disasters/ "
                                "(the OWID file has deaths, not event counts)")
    if profile is not None:
        np.expm1(profile).to_csv(OUT / "deaths_per_million_by_type.csv")
        fig_types(np.expm1(profile), OUT / "fig_dp1_deaths_by_type.png")
        summary["deaths_share_by_type"] = (np.expm1(profile).sum() / np.expm1(profile).sum().sum()).round(3).to_dict()

    # ---------------------------------------------- (c) K-means clustering
    ksel = kmeans_selection(scores.values)
    ksel.to_csv(OUT / "unsupervised_kmeans_selection.csv", index=False)
    label, dist, centres = cluster_years(scores)
    centres.to_csv(OUT / "unsupervised_kmeans_centres.csv", index_label="cluster")
    fig_clusters(scores, label, OUT / "fig_dp2_clusters.png")

    # --------------------------------------------- (d) Isolation Forest
    iso_features = scores if profile is None else scores.join(profile)
    flags = anomalies(iso_features, scores)
    fig_anomalies(scores, flags, OUT / "fig_dp3_anomalies.png")

    # ------------------------------------------ (e) semi-supervised
    # Two feature sets: the two death-rate indicators (a consistency check of the
    # clusters), and the disaster-type profile (does the kind of disaster alone
    # tell a major-disaster year apart?).
    seeds = pick_seeds(label, dist)
    feature_sets = {"indicators": pd.DataFrame({"disaster_deaths_pm_log": log_pm,
                                                "covid_deaths_pm_log": covid_log_pm})}
    if profile is not None:
        feature_sets["type_profile"] = profile.join(covid_log_pm)
    semi, semi_tables = {}, {}
    for fs, feats in feature_sets.items():
        semi_tables[fs], semi[fs] = semi_supervised(feats, label, seeds)
        for method, r in semi[fs].items():
            r["confusion"].to_csv(OUT / f"semi_supervised_{fs}_{method}_confusion.csv", index_label="kmeans")
    semi_table = semi_tables["indicators"]
    fig_semi(scores, semi_table, OUT / "fig_dp4_semi_supervised.png")

    # ------------------------------------- (f) classification metrics
    # Supervised counterpart of (e): KNN, SVM and Random Forest learn the clusters from
    # all labelled years (stratified 4-fold cross-validation; the pandemic cluster has 4 years).
    code = {n: i for i, n in enumerate(CLUSTER_NAMES)}
    y_all = label.map(code).values
    cls_rows, cms = [], {}
    for fs, feats in feature_sets.items():
        fs_name = "death-rate indicators" if fs == "indicators" else "disaster-type profile"
        for method, r in semi[fs].items():
            nice = "Label spreading" if method == "label_spreading" else "Self-training"
            cls_rows.append({"task": f"Clusters, {len(label) - len(seeds)} hidden years (semi-supervised)",
                             "features": fs_name, "model": nice, **r.pop("metrics")})
            cms[f"{nice}, {fs_name}"] = r["confusion"]
        folds = int(min(5, label.value_counts().min()))
        for name, (pred, pr) in cv_classify(feats.values, y_all, [0, 1, 2], folds=folds).items():
            cls_rows.append({"task": f"Clusters, all years ({folds}-fold CV)", "features": fs_name, "model": name,
                             **class_metrics(y_all, pred, [0, 1, 2], pr)})
            if name == "Random Forest":
                cms[f"Random Forest, {fs_name} ({folds}-fold CV)"] = confusion_frame(y_all, pred, [0, 1, 2],
                                                                                    CLUSTER_NAMES)
    zf = flags.z_rule.values
    iso_m = class_metrics(zf.astype(int), flags.isolation_forest.values.astype(int), [0, 1],
                          np.column_stack([-flags.isolation_score.values, flags.isolation_score.values]))
    cls_rows.append({"task": "Unusual years, Isolation Forest vs |z| > 2 rule", "features": "scores and type profile",
                     "model": "Isolation Forest", **iso_m})
    cms["Isolation Forest vs |z| > 2 rule"] = confusion_frame(zf.astype(int), flags.isolation_forest.values.astype(int),
                                                              [0, 1], ["normal", "unusual"])
    cls_table = pd.DataFrame(cls_rows)
    cls_table.to_csv(OUT / "classification_metrics.csv", index=False)
    pd.concat({k: v.stack() for k, v in cms.items()}, names=["panel", "true", "predicted"]).rename(
        "count").to_csv(OUT / "confusion_matrices.csv")
    keep = ["Label spreading, death-rate indicators", "Self-training, death-rate indicators",
            "Random Forest, death-rate indicators (4-fold CV)", "Self-training, disaster-type profile",
            "Random Forest, disaster-type profile (4-fold CV)", "Isolation Forest vs |z| > 2 rule"]
    plotting.confusion_grid({k: cms[k] for k in keep if k in cms}, OUT / "fig_dp6_confusion_matrices.png", ncols=3)
    summary["classification"] = cls_table.round(4).to_dict(orient="records")

    years = scores.join(label).join(dist.round(4)).join(flags).join(semi_table[["seed"]])
    for fs, t in semi_tables.items():
        years = years.join(t[["label_spreading", "self_training"]].add_suffix(f"_{fs}"))
    years.to_csv(OUT / "years_clusters_anomalies_semi.csv", index_label="year")

    summary["kmeans"] = {
        "selection": ksel.round(4).to_dict(orient="records"),
        "k": config.KMEANS_K,
        "counts": label.value_counts().reindex(CLUSTER_NAMES, fill_value=0).astype(int).to_dict(),
        "years": {n: [int(t) for t in label.index[label == n]] for n in CLUSTER_NAMES if n != "ordinary"},
        "centres": centres.round(3).to_dict(orient="index"),
    }
    summary["anomalies"] = {
        "isolation_forest": [int(t) for t in flags.index[flags.isolation_forest]],
        "z_rule": [int(t) for t in flags.index[flags.z_rule]],
        "features": list(iso_features.columns),
    }
    summary["semi_supervised"] = {
        "seeds": [int(t) for t in seeds],
        "seed_counts": label[seeds].value_counts().reindex(CLUSTER_NAMES, fill_value=0).astype(int).to_dict(),
        **{fs: {"features": list(feature_sets[fs].columns),
                **{m: {k: v for k, v in r.items() if k != "confusion"}
                   | {"confusion": r["confusion"].to_dict(orient="index")} for m, r in semi[fs].items()}}
           for fs in semi},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ------------------------------------------------ original two figures
    fig, ax = plotting.new_axes("Disaster deaths per million, log(1 + x)")
    ax.plot(log_pm.index, log_pm.values, color=plotting.DOMAIN_COLOR["disasters"], lw=1.6)
    ax.axvspan(config.TRAIN_END + 0.5, config.YEAR_END, color="#EEEEEE", zorder=0)
    ax.text(config.TRAIN_END + 1, ax.get_ylim()[1] * 0.95, "test years", fontsize=8, va="top")
    plotting.finish(fig, ax, OUT / "disasters_log_per_million.png", legend=False)

    fig, ax = plotting.new_axes("Standardized score (higher = more stress)")
    ax.plot(disasters.index, disasters["score"], color=plotting.DOMAIN_COLOR["disasters"], lw=1.6, label="Disasters")
    ax.plot(pandemic.index, pandemic["score"], color=plotting.DOMAIN_COLOR["pandemic"], lw=1.6, label="Pandemic")
    plotting.finish(fig, ax, OUT / "disasters_pandemic_scores.png")

    ls, st = semi["indicators"]["label_spreading"], semi["indicators"]["self_training"]
    print(f"[disasters_pandemics] skewness {skew['disasters_skew_per_million']:.2f} -> "
          f"{skew['disasters_skew_after_log']:.2f} after the log transform")
    print(f"[disasters_pandemics] K-means: {summary['kmeans']['counts']}; "
          f"Isolation Forest flags {summary['anomalies']['isolation_forest']}")
    print(f"[disasters_pandemics] semi-supervised from {len(seeds)} known years: label spreading "
          f"{ls['share']:.0%}, self-training {st['share']:.0%} of {ls['hidden']} hidden years agree with K-means")
    print(f"[disasters_pandemics] results in {OUT}")


if __name__ == "__main__":
    main()
