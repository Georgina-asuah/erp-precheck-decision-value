"""Cost model and intervention policies.

Cost model (after Fahrenkrog-Petersen et al., 2022, KAIS)
---------------------------------------------------------
For case i with rework indicator y_i and rework cost C_i:
    not intervened:  cost_i = y_i * C_i
    intervened:      cost_i = c + (1 - e) * y_i * C_i
c  = cost of one intervention (pre-release buyer check), expressed relative to
     the mean rework cost (mean C_i = 1 on the training fold);
e  = mitigation effectiveness: share of rework an intervention prevents.

The BPIC 2019 log contains no logged interventions, so ``e`` is NOT estimated
from data: it is an assumption swept in a sensitivity analysis. All conclusions
are about the robustness of policy rankings under assumed effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cost_ref(train: pd.DataFrame, regime: str) -> float:
    """Normalising constant so that mean C_i = 1 on the training fold."""
    v = train["value"].clip(lower=0).values
    if regime == "value_linear":
        return float((v + 1.0).mean())
    if regime == "value_log":
        return float((1.0 + np.log1p(v)).mean())
    return float(np.sqrt(v + 1.0).mean())        # 'value' (square root); unused for 'uniform'


def rework_cost(df: pd.DataFrame, regime: str, ref_scale: float) -> np.ndarray:
    """Per-case rework cost C_i, normalised to mean 1 on the training fold.

    'uniform' = 1. 'value' = sqrt(1 + v): effort grows with order value, but less than
    proportionally (main assumption). Sensitivity regimes: 'value_log' = 1 + log(1 + v)
    (weaker growth) and 'value_linear' = 1 + v (proportional). All are modelling
    assumptions reported as such.
    """
    v = df["value"].clip(lower=0).values
    if regime == "uniform":
        return np.ones(len(df))
    if regime == "value":
        return np.sqrt(v + 1.0) / ref_scale
    if regime == "value_log":
        return (1.0 + np.log1p(v)) / ref_scale
    if regime == "value_linear":
        return (v + 1.0) / ref_scale
    raise ValueError(regime)


def realised_cost(act: np.ndarray, y: np.ndarray, C: np.ndarray, c: float, e: float) -> np.ndarray:
    act = act.astype(bool)
    return np.where(act, c + (1 - e) * y * C, y * C)


# ---------------- policies (return boolean intervene vector) ----------------

def p_never(n):
    return np.zeros(n, bool)


def p_always(n):
    return np.ones(n, bool)


def p_bayes(p, C, c, e):
    """Expected-cost-minimising rule: intervene iff p*e*C > c (needs calibrated p)."""
    return p * e * C > c


def p_oracle(y, C, c, e):
    return (y == 1) & (e * C > c)


def fit_risk_map(score_cal, y_cal):
    """Isotonic map from a single risk feature to a probability, fitted on the calibration fold.

    Used by the transparent expected-loss rule, so that it gets the same calibration step as
    the ML policies. The map is monotone, so the rule still uses one feature only.
    """
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(score_cal, y_cal)


def tune_threshold(score_cal, y_cal, C_cal, c, e, grid=None):
    """Pick the score threshold minimising cost on the calibration fold.

    No intervention is always a candidate: the search starts from its cost and returns an
    infinite threshold (intervene on nothing) when no finite threshold beats it.
    """
    if grid is None:
        grid = np.unique(np.quantile(score_cal, np.linspace(0, 1, 101)))
    best_t, best = np.inf, realised_cost(p_never(len(y_cal)), y_cal, C_cal, c, e).mean()
    for t in grid:
        cost = realised_cost(score_cal >= t, y_cal, C_cal, c, e).mean()
        if cost < best - 1e-12:
            best, best_t = cost, t
    return best_t


def p_capacity(score, week, kappa):
    """Within each calendar week intervene on the top-kappa share by score."""
    act = np.zeros(len(score), bool)
    s = pd.Series(score)
    for _, idx in s.groupby(week).groups.items():
        idx = np.asarray(idx)
        k = int(np.floor(kappa * len(idx)))
        if k > 0:
            top = idx[np.argsort(-s.values[idx], kind="mergesort")[:k]]
            act[top] = True
    return act


def p_governed(p, C, c, e, value, v_cut, p_floor):
    """Bayes rule plus mandatory review of high-value items whose risk >= p_floor."""
    return p_bayes(p, C, c, e) | ((value >= v_cut) & (p >= p_floor))


# ---------------- evaluation helpers ----------------

# ---- cluster bootstrap -------------------------------------------------------------
# Items of the same purchasing document (or vendor) share outcomes, so resampling single
# items understates uncertainty. run/robustness/ensembles register the test fold's cluster
# labels once; every paired bootstrap on arrays of that length then resamples clusters.
_CLUSTER = {"codes": None, "name": "none"}


def set_clusters(labels, name="doc"):
    """Register cluster labels for the test fold (None = item-level bootstrap)."""
    if labels is None:
        _CLUSTER.update(codes=None, name="none")
    else:
        _CLUSTER.update(codes=pd.factorize(np.asarray(labels))[0], name=name)


CLUSTER_COLUMNS = {"doc": "purch_doc", "vendor": "vendor"}
CLUSTER_WORDS = {"doc": "purchasing documents", "vendor": "vendors", "none": "items"}


def register_test_clusters(test: pd.DataFrame, choice: str | None = None):
    """Use the test fold's purchasing documents (default), vendors or no clusters.

    The choice comes from the argument or the environment variable P2P_CLUSTER.
    """
    import os
    choice = choice or os.environ.get("P2P_CLUSTER", "doc")
    if choice == "none" or CLUSTER_COLUMNS.get(choice) not in test:
        set_clusters(None)
    else:
        set_clusters(test[CLUSTER_COLUMNS[choice]].values, choice)
    return cluster_name()


def cluster_codes_for(df: pd.DataFrame):
    """Cluster codes for any frame (e.g. one rolling-origin window), using the registered unit."""
    col = CLUSTER_COLUMNS.get(cluster_name())
    if col is None or col not in df:
        return None
    return pd.factorize(df[col].values)[0]


def bootstrap_unit():
    """Words for captions: what the bootstrap resamples."""
    return CLUSTER_WORDS[cluster_name()]


def cluster_codes(n):
    c = _CLUSTER["codes"]
    return c if c is not None and len(c) == n else None


def cluster_name():
    return _CLUSTER["name"]


def paired_bootstrap(cost_a: np.ndarray, cost_b: np.ndarray, B=1000, seed=0, groups=None) -> dict:
    """Mean per-case cost difference (a - b) with 95% CI and two-sided p-value.

    Resamples whole clusters (purchasing documents by default) when cluster labels are
    registered for arrays of this length; otherwise resamples items.
    """
    rng = np.random.default_rng(seed)
    d = cost_a - cost_b
    n = len(d)
    codes = groups if groups is not None else cluster_codes(n)
    means = np.empty(B)
    if codes is None:
        for b in range(B):
            means[b] = d[rng.integers(0, n, n)].mean()
    else:
        G = int(codes.max()) + 1
        dsum = np.bincount(codes, weights=d, minlength=G)
        cnt = np.bincount(codes, minlength=G).astype(float)
        for b in range(B):
            w = np.bincount(rng.integers(0, G, G), minlength=G)
            means[b] = (w @ dsum) / (w @ cnt)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "p": float(min(p, 1.0))}


def normalised_saving(cost_policy, cost_never, cost_oracle):
    denom = cost_never - cost_oracle
    return float((cost_never - cost_policy) / denom) if denom > 0 else float("nan")
