"""Models and metrics used by every module and by combine.py.

All evaluation is time-based: train on years <= TRAIN_END, test on later years,
never shuffled.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import silhouette_score

import config

# scikit-learn 1.9 announces that SVC(probability=True) will change in a later version; results are unaffected.
warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def split(y: pd.Series, train_end: int = config.TRAIN_END):
    return y.loc[:train_end], y.loc[train_end + 1:]


def trend_and_naive_eval(y: pd.Series, train_end: int = config.TRAIN_END):
    """Linear/quadratic/cubic trends and two naive guesses.

    Returns (metrics table, predictions on the test years).
    """
    train, test = split(y, train_end)
    x0 = float(np.mean(np.asarray(train.index)))
    xs = lambda idx: (np.asarray(idx) - x0) / 50.0  # centred and scaled for a stable fit
    preds = {}
    for degree, name in ((1, "Linear trend"), (2, "Quadratic trend"), (3, "Cubic trend")):
        coef = np.polyfit(xs(train.index), train.values, degree)
        preds[name] = np.polyval(coef, xs(test.index))
    preds["Naive: last value"] = np.full(len(test), train.iloc[-1])
    preds["Naive: training mean"] = np.full(len(test), train.mean())
    table = pd.DataFrame(
        [{"model": m, "MAE": mae(test, p), "RMSE": rmse(test, p)} for m, p in preds.items()]
    )
    return table, pd.DataFrame(preds, index=test.index)


def lag_matrix(features: pd.DataFrame, lags=config.RF_LAGS) -> pd.DataFrame:
    parts = {f"{c}_lag{k}": features[c].shift(k) for c in features.columns for k in lags}
    return pd.DataFrame(parts, index=features.index)


def rf_lag_eval(target: pd.Series, features: pd.DataFrame, train_end: int = config.TRAIN_END,
                n_trees: int = config.RF_TREES, seed: int = config.SEED):
    """Random Forest predicting target(t) from features at t-1 and t-2.

    One-step-ahead: the lagged features of a test year are the real values.
    Returns (metrics row, importances, test predictions).
    """
    data = lag_matrix(features).join(target.rename("y")).dropna()
    train, test = data.loc[:train_end], data.loc[train_end + 1:]
    X_cols = [c for c in data.columns if c != "y"]
    rf = RandomForestRegressor(n_estimators=n_trees, random_state=seed, n_jobs=1)
    rf.fit(train[X_cols], train["y"])
    pred = rf.predict(test[X_cols])
    row = {"model": "Random Forest (lags)", "MAE": mae(test["y"], pred), "RMSE": rmse(test["y"], pred)}
    imp = pd.Series(rf.feature_importances_, index=X_cols).sort_values(ascending=False)
    return row, imp, pd.Series(pred, index=test.index, name="Random Forest (lags)")


def kmeans_selection(X, ks=config.KMEANS_K_RANGE, seed: int = config.SEED) -> pd.DataFrame:
    """Inertia (elbow) and silhouette for each k."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": float(km.inertia_),
                     "silhouette": float(silhouette_score(X, km.labels_))})
    return pd.DataFrame(rows)


def run_domain_models(domain: str, table: pd.DataFrame, meta: dict, outdir):
    """The ML every member runs on their own domain.

    * trend fits and naive baselines on the domain score (time split)
    * Random Forest on the domain's own indicators, lagged 1-2 years
    * K-means model selection on the score (elbow, silhouette)
    * years with an extreme score (|z| > 2)
    Writes CSVs into outdir and returns a dict of the main numbers.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    score = table["score"]

    trend, test_preds = trend_and_naive_eval(score)
    scored = [i["name"] for i in meta["indicators"] if not i["aux"]]
    rf_row, importance, rf_pred = rf_lag_eval(score, table[[f"{n}_z" for n in scored]])
    metrics = pd.concat([trend, pd.DataFrame([rf_row])], ignore_index=True)
    metrics.insert(0, "domain", domain)
    metrics.to_csv(outdir / f"{domain}_test_errors.csv", index=False)
    importance.rename("importance").to_csv(outdir / f"{domain}_rf_importance.csv", index_label="feature")

    ksel = kmeans_selection(score.values)
    ksel.to_csv(outdir / f"{domain}_kmeans_selection.csv", index=False)

    extreme = table.loc[score.abs() > 2, ["score"]]
    extreme.to_csv(outdir / f"{domain}_extreme_years.csv")

    best = metrics.loc[metrics["MAE"].idxmin()]
    return {
        "domain": domain,
        "best_model_on_test": best["model"],
        "best_MAE": float(best["MAE"]),
        "naive_last_MAE": float(metrics.loc[metrics.model == "Naive: last value", "MAE"].iloc[0]),
        "best_k_by_silhouette": int(ksel.loc[ksel.silhouette.idxmax(), "k"]),
        "extreme_years": [int(y) for y in extreme.index],
    }


# ------------------------------------------------------- classification metrics
def class_metrics(y_true, y_pred, labels, proba=None) -> dict:
    """Accuracy, macro precision / recall / F1 / specificity and one-vs-rest ROC AUC.

    labels  all class codes in order (the columns of `proba`).
    proba   optional (n, len(labels)) class probabilities or scores; ROC AUC is the
            mean over the classes that have both positive and negative examples.
    Macro averages are over the classes present in y_true or y_pred.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = [c for c in labels if c in set(y_true) | set(y_pred)]
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=present)
    spec = []
    for i in range(len(present)):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        spec.append(tn / (tn + fp) if tn + fp else np.nan)
    auc = np.nan
    if proba is not None:
        proba = np.asarray(proba, dtype=float)
        aucs = [roc_auc_score(y_true == c, proba[:, j]) for j, c in enumerate(labels)
                if 0 < (y_true == c).sum() < len(y_true)]
        auc = float(np.mean(aucs)) if aucs else np.nan
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(p), "recall": float(r),
            "f1": float(f), "specificity": float(np.nanmean(spec)), "roc_auc": auc, "n": int(len(y_true))}


def confusion_frame(y_true, y_pred, labels, names) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=labels)
    return pd.DataFrame(cm, index=pd.Index(names, name="true"), columns=pd.Index(names, name="predicted"))


def classifiers(seed: int = config.SEED) -> dict:
    """The three supervised classifiers used throughout (KNN and SVM on standardized inputs)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return {"KNN (k = 5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
            "SVM (RBF kernel)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
            "Random Forest": RandomForestClassifier(n_estimators=config.RF_TREES, random_state=seed, n_jobs=1)}


def cv_classify(X, y, labels, folds: int, seed: int = config.SEED):
    """Stratified k-fold predictions and class probabilities for each classifier.

    Returns {model: (predictions, probabilities with columns in `labels` order)}.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = {}
    for name, model in classifiers(seed).items():
        pred = cross_val_predict(model, X, y, cv=cv)
        proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
        out[name] = (pred, proba)
    return out
