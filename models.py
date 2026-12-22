"""Chronological splitting, models, calibration and predictive metrics."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)


def chrono_split(cases: pd.DataFrame, test_frac: float = 0.25, calib_frac: float = 0.20,
                 deploy_at: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    """Deployment-time split with purging (after Weytjens & De Weerdt, 2022).

    A deployment time T is fixed (default: the (1 - test_frac) quantile of
    decision times). Test = cases decided at or after T. Fitting data = cases
    whose label was already observable at T (r <= T); cases decided before T
    but still open at T are purged, so no fitted label depends on events in
    the test period. The fitting data are split chronologically into train
    (earliest) and calibration (latest ``calib_frac``) folds.
    """
    c = cases.sort_values("t0")
    T = deploy_at if deploy_at is not None else c["t0"].quantile(1 - test_frac)
    test = c[c["t0"] >= T]
    fit = c[c["r"] <= T]
    b1 = fit["t0"].quantile(1 - calib_frac)
    train, calib = fit[fit["t0"] < b1], fit[fit["t0"] >= b1]
    return {"train": train, "calib": calib, "test": test,
            "bounds": (str(b1), str(T)),
            "purged": int(((c["t0"] < T) & (c["r"] > T)).sum())}


def _pre(num, cat, scale: bool, dense: bool = False):
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                              sparse_output=not dense), cat),
    ], sparse_threshold=0.0 if dense else 0.3)


def make_model(kind: str, num, cat, seed: int = 0):
    if kind == "logreg":
        return Pipeline([("pre", _pre(num, cat, True)),
                         ("clf", LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs"))])
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return Pipeline([("pre", _pre(num, cat, False)),
                         ("clf", LGBMClassifier(n_estimators=400, learning_rate=0.05,
                                                num_leaves=31, min_child_samples=50,
                                                subsample=0.8, subsample_freq=1,
                                                colsample_bytree=0.8, reg_lambda=1.0,
                                                random_state=seed, verbose=-1, n_jobs=2))])
    # additional tree ensembles for the model-family robustness check (Sec. 4.8).
    # Hyperparameters are fixed a priori to common defaults, not tuned on test data.
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return Pipeline([("pre", _pre(num, cat, False, dense=True)),
                         ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=20,
                                                        max_features="sqrt", n_jobs=2, random_state=seed))])
    if kind == "et":
        from sklearn.ensemble import ExtraTreesClassifier
        return Pipeline([("pre", _pre(num, cat, False, dense=True)),
                         ("clf", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=20,
                                                      max_features="sqrt", n_jobs=2, random_state=seed))])
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return Pipeline([("pre", _pre(num, cat, False, dense=True)),
                         ("clf", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                                max_leaf_nodes=31, min_samples_leaf=50,
                                                                l2_regularization=1.0, early_stopping=False,
                                                                random_state=seed))])
    if kind == "xgb":
        from xgboost import XGBClassifier
        return Pipeline([("pre", _pre(num, cat, False, dense=True)),
                         ("clf", XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                                               subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                               min_child_weight=5, tree_method="hist", n_jobs=2,
                                               random_state=seed, verbosity=0))])
    if kind == "cat":
        from catboost import CatBoostClassifier
        return Pipeline([("pre", _pre(num, cat, False, dense=True)),
                         ("clf", CatBoostClassifier(iterations=600, learning_rate=0.05, depth=6,
                                                    l2_leaf_reg=3.0, random_seed=seed, verbose=0,
                                                    thread_count=2, allow_writing_files=False))])
    raise ValueError(kind)


class Calibrated:
    """Model + isotonic map fitted on a later, disjoint calibration fold."""

    def __init__(self, model, num, cat):
        self.model, self.cols = model, list(num) + list(cat)
        self.iso = None

    def fit(self, train: pd.DataFrame, y="y"):
        self.model.fit(train[self.cols], train[y])
        return self

    def raw(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.cols])[:, 1]

    def calibrate(self, calib: pd.DataFrame, y="y"):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
        self.iso.fit(self.raw(calib), calib[y].values)
        return self

    def proba(self, df: pd.DataFrame) -> np.ndarray:
        p = self.raw(df)
        return self.iso.predict(p) if self.iso is not None else p


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with equal-mass bins."""
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    n = len(p)
    return float(sum(len(ch) / n * abs(y[ch].mean() - p[ch].mean()) for ch in chunks if len(ch)))


def pred_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "ece": ece(y, p)}


def bootstrap_metric_diff(y, p_a, p_b, fn, B=1000, seed=0):
    """Paired bootstrap of fn(y, p_a) - fn(y, p_b), resampling clusters when registered
    (a direct test instead of comparing two separate intervals)."""
    from .policies import cluster_codes
    rng = np.random.default_rng(seed)
    n = len(y)
    codes = cluster_codes(n)
    if codes is not None:
        order = np.argsort(codes, kind="stable")
        members = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
        G = len(members)
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n) if codes is None else np.concatenate([members[g] for g in rng.integers(0, G, G)])
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p_a[i]) - fn(y[i], p_b[i]))
    vals = np.asarray(vals)
    return {"diff": float(fn(y, p_a) - fn(y, p_b)), "lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5)), "p": float(min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean())))}


def bootstrap_metric_ci(y, p, fn, B=300, seed=0):
    """Percentile CI of a metric; resamples whole clusters when they are registered."""
    from .policies import cluster_codes
    rng = np.random.default_rng(seed)
    n = len(y)
    codes = cluster_codes(n)
    if codes is not None:
        order = np.argsort(codes, kind="stable")
        bounds = np.flatnonzero(np.diff(codes[order])) + 1
        members = np.split(order, bounds)
        G = len(members)
    vals = []
    for _ in range(B):
        if codes is None:
            i = rng.integers(0, n, n)
        else:
            i = np.concatenate([members[g] for g in rng.integers(0, G, G)])
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
