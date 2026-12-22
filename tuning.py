"""Hyper-parameter search, an MLP baseline and model selection by decision cost.

* Search: inside the training fold, the latest 20% of items (by decision time) form an inner
  validation fold; configurations are scored by log loss there (a proper scoring rule, which the
  Bayes decision rule needs). Logistic regression: grid over C. LightGBM and MLP: random search.
  The best configuration is refitted on the whole training fold and calibrated on the
  calibration fold, exactly like the main models. The test fold is not used for any choice.
* Selection: besides raw PR-AUC on the calibration fold (the paper's criterion), each candidate
  gets a cross-fitted decision cost on the calibration fold: the fold is split in two by time,
  the isotonic map is fitted on one half and the base-case Bayes decisions are costed on the
  other, and vice versa. The candidate with the lowest cost (per regime) is the cost-selected model.
* Report: test-fold PR-AUC, normalised savings and differences to the best tuned rule and to the
  transparent expected-loss rule for every candidate; a table of hyper-parameters for all
  learners (fixed values from models.make_model, search spaces and chosen values).

usage: python -m p2p.tuning <log> <out dir> [--horizon 90] [--B 300] [--trials-gbm 40] [--trials-mlp 12]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from .build import OUTCOMES, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, _pre, chrono_split, make_model, pred_metrics
from .policies import (bootstrap_unit, cost_ref, normalised_saving, p_bayes, paired_bootstrap,
                       realised_cost, register_test_clusters, rework_cost)
from .run import BASE_C, BASE_E, EL_RULE, Ctx, best_rule, evaluate_policies, fmt, write_table

LR_GRID = [float(c) for c in np.logspace(-3, 2, 11)]
GBM_SPACE = {"num_leaves": [15, 31, 63, 127], "learning_rate": (0.01, 0.1), "n_estimators": [200, 400, 800],
             "min_child_samples": [20, 50, 100, 200], "colsample_bytree": [0.5, 0.8, 1.0],
             "subsample": [0.6, 0.8, 1.0], "reg_lambda": [0.0, 1.0, 5.0, 10.0]}
MLP_SPACE = {"hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)], "alpha": (1e-5, 1e-2),
             "learning_rate_init": [1e-3, 3e-3]}


def build(kind, params, num, cat, seed=0):
    if kind == "logreg":
        return Pipeline([("pre", _pre(num, cat, True)),
                         ("clf", LogisticRegression(max_iter=2000, solver="lbfgs", **params))])
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return Pipeline([("pre", _pre(num, cat, False)),
                         ("clf", LGBMClassifier(subsample_freq=1, random_state=seed, verbose=-1, n_jobs=2, **params))])
    if kind == "mlp":
        return Pipeline([("pre", _pre(num, cat, True, dense=True)),
                         ("clf", MLPClassifier(batch_size=512, early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=8, max_iter=200, random_state=seed, **params))])
    raise ValueError(kind)


def sample(space, rng):
    out = {}
    for k, v in space.items():
        if isinstance(v, tuple):                                    # log-uniform range
            out[k] = float(np.exp(rng.uniform(np.log(v[0]), np.log(v[1]))))
        else:
            out[k] = v[rng.integers(len(v))]
    return out


def search(kind, configs, inner_tr, inner_va, num, cat):
    rows = []
    for i, params in enumerate(configs):
        t = time.time()
        m = build(kind, params, num, cat).fit(inner_tr[num + cat], inner_tr["y"])
        p = np.clip(m.predict_proba(inner_va[num + cat])[:, 1], 1e-6, 1 - 1e-6)
        rows.append({"learner": kind, "trial": i, "params": json.dumps(params, default=str),
                     "val_log_loss": log_loss(inner_va["y"], p), "val_pr_auc": average_precision_score(inner_va["y"], p),
                     "seconds": time.time() - t})
        print(f"  {kind} trial {i}: log loss {rows[-1]['val_log_loss']:.5f}  PR-AUC {rows[-1]['val_pr_auc']:.3f}", flush=True)
    return pd.DataFrame(rows)


def crossfit_cost(raw_ca, ca, tr):
    """Cross-fitted base-case cost on the calibration fold, normalised (per regime)."""
    order = np.argsort(ca["t0"].values, kind="stable")
    halves = np.array_split(order, 2)
    out = {}
    for regime in ("uniform", "value"):
        C = rework_cost(ca, regime, cost_ref(tr, regime))
        y = ca["y"].values
        cost = np.empty(len(y))
        for a, b in ((0, 1), (1, 0)):
            fit, ev = halves[a], halves[b]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw_ca[fit], y[fit])
            p = iso.predict(raw_ca[ev])
            cost[ev] = realised_cost(p_bayes(p, C[ev], BASE_C, BASE_E), y[ev], C[ev], BASE_C, BASE_E)
        out[regime] = 1000 * cost.mean()
    return out


def main(log, out_dir, horizon=90, B=300, trials_gbm=40, trials_mlp=12, ev=None, q=None, seed=0):
    out = Path(out_dir)
    for sub in ("results", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if ev is None:
        ev, q = load_log(log)
    synthetic = bool(q["synthetic"])
    cases = build_cases(ev, BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"]))
    split = chrono_split(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    register_test_clusters(te)
    fsets = feature_sets(cases)
    num, cat = fsets["object"]
    cut = tr["t0"].quantile(0.8)
    inner_tr, inner_va = tr[tr["t0"] < cut], tr[tr["t0"] >= cut]
    rng = np.random.default_rng(seed)
    trials = pd.concat([
        search("logreg", [{"C": c} for c in LR_GRID], inner_tr, inner_va, num, cat),
        search("lgbm", [sample(GBM_SPACE, rng) for _ in range(trials_gbm)], inner_tr, inner_va, num, cat),
        search("mlp", [sample(MLP_SPACE, rng) for _ in range(trials_mlp)], inner_tr, inner_va, num, cat),
    ], ignore_index=True)
    trials.to_csv(out / "results/tuning_trials.csv", index=False)
    best = trials.loc[trials.groupby("learner")["val_log_loss"].idxmin()].set_index("learner")

    cands = {"LR-object (default)": make_model("logreg", num, cat),
             "GBM-object (default)": make_model("lgbm", num, cat),
             "LR-object (tuned)": build("logreg", json.loads(best.loc["logreg", "params"]), num, cat),
             "GBM-object (tuned)": build("lgbm", _fix(json.loads(best.loc["lgbm", "params"])), num, cat),
             "MLP-object (tuned)": build("mlp", _fix(json.loads(best.loc["mlp", "params"])), num, cat)}
    rows = []
    for name, model in cands.items():
        t = time.time()
        m = Calibrated(model, num, cat).fit(tr).calibrate(ca)
        raw_ca = m.raw(ca)
        pr = {"te_raw": m.raw(te), "te_cal": m.proba(te), "ca_raw": raw_ca, "ca_cal": m.proba(ca)}
        met = pred_metrics(te["y"].values, pr["te_cal"])
        cf = crossfit_cost(raw_ca, ca, tr)
        rec = {"candidate": name, "calib_pr_auc_raw": average_precision_score(ca["y"], raw_ca),
               "calib_crossfit_cost_uniform": cf["uniform"], "calib_crossfit_cost_value": cf["value"],
               "test_pr_auc": met["pr_auc"], "test_roc_auc": met["roc_auc"], "test_ece": met["ece"]}
        for regime in ("uniform", "value"):
            ctx = Ctx(split, fsets, regime)
            pol = evaluate_policies(ctx, {name: pr}, BASE_C, BASE_E, name)
            br = best_rule(ctx, BASE_C, BASE_E)
            nv, oc = pol["No intervention"][1].mean(), pol["Oracle (perfect information)"][1].mean()
            ml = pol[f"ML-Bayes {name}"][1]
            pb, pe = paired_bootstrap(ml, pol[br][1], B=B), paired_bootstrap(ml, pol[EL_RULE][1], B=B)
            rec.update({f"{regime}_saving": normalised_saving(ml.mean(), nv, oc),
                        f"{regime}_ml_vs_rule": 1000 * pb["diff"], f"{regime}_ml_vs_rule_lo": 1000 * pb["lo"],
                        f"{regime}_ml_vs_rule_hi": 1000 * pb["hi"], f"{regime}_ml_vs_el": 1000 * pe["diff"],
                        f"{regime}_ml_vs_el_lo": 1000 * pe["lo"], f"{regime}_ml_vs_el_hi": 1000 * pe["hi"]})
        rows.append(rec)
        print(f"{name:22s} test PR-AUC {met['pr_auc']:.3f}  value saving {rec['value_saving']:.3f}  ({time.time() - t:.0f}s)",
              flush=True)
    res = pd.DataFrame(rows)
    sel = {"PR-AUC (paper)": res.loc[res["calib_pr_auc_raw"].idxmax(), "candidate"],
           "cost, uniform": res.loc[res["calib_crossfit_cost_uniform"].idxmin(), "candidate"],
           "cost, value": res.loc[res["calib_crossfit_cost_value"].idxmin(), "candidate"]}
    res["selected_by"] = [", ".join(k for k, v in sel.items() if v == c) for c in res["candidate"]]
    res.to_csv(out / "results/tuning.csv", index=False)
    (out / "results/tuning_selection.json").write_text(json.dumps(sel, indent=1))
    write_tables(res, best, num, cat, out, synthetic, trials_gbm, trials_mlp)
    print(res.round(4).to_string()); print(sel)
    return res, trials


def _fix(params):
    if "hidden_layer_sizes" in params:
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    return params


def write_tables(res, best, num, cat, out, synthetic, trials_gbm, trials_mlp):
    unit = bootstrap_unit()

    def cell(d, lo, hi):
        return f"{d:+.1f}" + ("*" if (hi < 0 or lo > 0) else "")
    tab = pd.DataFrame({
        "Candidate": res["candidate"], "PR-AUC calib.": res["calib_pr_auc_raw"].map(fmt),
        "Cross-fitted cost unif. / value": [f"{a:.1f} / {b:.1f}" for a, b in
                                            zip(res["calib_crossfit_cost_uniform"], res["calib_crossfit_cost_value"])],
        "PR-AUC test": res["test_pr_auc"].map(fmt),
        "Saving unif.": res["uniform_saving"].map(fmt),
        "vs rule unif.": [cell(*v) for v in zip(res["uniform_ml_vs_rule"], res["uniform_ml_vs_rule_lo"], res["uniform_ml_vs_rule_hi"])],
        "Saving value": res["value_saving"].map(fmt),
        "vs rule value": [cell(*v) for v in zip(res["value_ml_vs_rule"], res["value_ml_vs_rule_lo"], res["value_ml_vs_rule_hi"])],
        "vs EL rule value": [cell(*v) for v in zip(res["value_ml_vs_el"], res["value_ml_vs_el_lo"], res["value_ml_vs_el_hi"])],
        "Selected by": res["selected_by"].replace("", "--")})
    write_table(tab, out / "tables/tab_tuning.tex",
                "Default versus tuned learners and a multilayer perceptron (object-context features, isotonic calibration, "
                f"$c={BASE_C}$, $e={BASE_E}$). Tuning used the latest 20\\% of the training fold for validation (log loss). "
                "Cross-fitted cost: base-case cost per 1,000 calibration items with the isotonic map fitted on the other half "
                "of the calibration fold. Differences in cost per 1,000 test items against the best tuned rule and the "
                f"expected-loss (EL) rule; * marks 95\\% intervals (paired bootstrap over {unit}) that exclude zero.",
                "tab:tuning", synthetic, "lrrrrrrrrl")

    from .models import make_model
    keys = {"logreg": ["C", "max_iter", "solver"],
            "lgbm": ["n_estimators", "learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree", "reg_lambda"],
            "xgb": ["n_estimators", "learning_rate", "max_depth", "subsample", "colsample_bytree"],
            "cat": ["iterations", "learning_rate", "depth"],
            "hgb": ["max_iter", "learning_rate", "max_leaf_nodes", "min_samples_leaf"],
            "rf": ["n_estimators", "min_samples_leaf", "max_features"],
            "et": ["n_estimators", "min_samples_leaf", "max_features"]}
    names = {"logreg": "Logistic regression", "lgbm": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost",
             "hgb": "HistGradientBoosting", "rf": "Random forest", "et": "Extra trees"}
    rows = []
    for kind, ks in keys.items():
        try:
            clf = make_model(kind, num, cat).named_steps["clf"]
        except Exception:                                        # optional packages not installed
            continue
        prm = clf.get_params()
        rows.append({"Learner": names[kind], "Setting": "fixed (paper)",
                     "Values": "; ".join(f"{k}={prm[k]}" for k in ks if k in prm)})
    space = {"logreg": f"C in 11 log-spaced values from 0.001 to 100",
             "lgbm": f"{trials_gbm} random draws: " + "; ".join(f"{k} in {v}" for k, v in GBM_SPACE.items()),
             "mlp": f"{trials_mlp} random draws: " + "; ".join(f"{k} in {v}" for k, v in MLP_SPACE.items())}
    for kind, lab in (("logreg", "Logistic regression"), ("lgbm", "LightGBM"), ("mlp", "MLP")):
        rows.append({"Learner": lab, "Setting": "search space", "Values": space[kind]})
        rows.append({"Learner": lab, "Setting": "chosen", "Values": "; ".join(
            f"{k}={(round(v, 5) if isinstance(v, float) else v)}" for k, v in json.loads(best.loc[kind, "params"]).items())})
    write_table(pd.DataFrame(rows), out / "tables/tab_hyperparameters.tex",
                "Hyper-parameters of all learners: the fixed values used in the paper's main analysis and learner comparison, "
                "and the search spaces and chosen values of the tuning check. Values not listed are library defaults. "
                "Ranges in parentheses are sampled log-uniformly.", "tab:hyperparameters", synthetic, "llp{11cm}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90); ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--trials-gbm", type=int, default=40); ap.add_argument("--trials-mlp", type=int, default=12)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B, a.trials_gbm, a.trials_mlp)
