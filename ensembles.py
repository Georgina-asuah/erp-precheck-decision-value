"""Model-family robustness check: seven learners (logistic regression and six tree
ensembles) on the same object features, calibration, decision rule and cost model.

The main analysis is unchanged: its model is still selected on the calibration
fold. This table shows how much the choice of ensemble matters.

usage: python -m p2p.ensembles <log> <out dir> [--horizon 90] [--B 300]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .build import OUTCOMES, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, chrono_split, make_model, pred_metrics
from .policies import (bootstrap_unit, cost_ref, register_test_clusters, normalised_saving, p_bayes, p_never, p_oracle, paired_bootstrap, realised_cost,
                       rework_cost, tune_threshold)
from .run import BASE_C, BASE_E, fmt, write_table

LEARNERS = [
    ("logreg", "Logistic regression", "linear"),
    ("lgbm", "LightGBM", "gradient boosting"),
    ("xgb", "XGBoost", "gradient boosting"),
    ("cat", "CatBoost", "gradient boosting"),
    ("hgb", "HistGradientBoosting", "gradient boosting"),
    ("rf", "Random forest", "bagging"),
    ("et", "Extra trees", "bagging"),
]


def best_rule_cost(tr, ca, te, regime):
    ref = cost_ref(tr, regime)
    Cca, Cte = rework_cost(ca, regime, ref), rework_cost(te, regime, ref)
    best = None
    for col in ("value", "vendor_hist_rate"):
        t = tune_threshold(ca[col].values, ca["y"].values, Cca, BASE_C, BASE_E)
        cc = realised_cost(ca[col].values >= t, ca["y"].values, Cca, BASE_C, BASE_E).mean()
        if best is None or cc < best[0]:
            best = (cc, col, t)
    rule = realised_cost(te[best[1]].values >= best[2], te["y"].values, Cte, BASE_C, BASE_E)
    return rule, Cte


def write_ensembles_table(df, out, synthetic):
    def cell(d, lo, hi):
        return f"{d:+.1f}" + ("*" if (hi < 0 or lo > 0) else "")

    tab = pd.DataFrame({
        "Learner": df["learner"].replace({"HistGradientBoosting": "HistGB", "Logistic regression": "Logistic regr."}),
        "Family": df["family"].replace({"gradient boosting": "boosting"}),
        "PR-AUC calib.": df["calib_pr_auc_raw"].map(fmt),
        "PR-AUC test": df["pr_auc"].map(fmt), "ROC-AUC test": df["roc_auc"].map(fmt),
        "Saving unif.": df["uniform_saving"].map(fmt),
        "Diff. unif.": [cell(d, l, h) for d, l, h in zip(df["uniform_diff"], df["uniform_lo"], df["uniform_hi"])],
        "Saving value": df["value_saving"].map(fmt),
        "Diff. value": [cell(d, l, h) for d, l, h in zip(df["value_diff"], df["value_lo"], df["value_hi"])],
    })
    write_table(tab, out / "tables/tab_ensembles.tex",
                f"Choice of learner: seven models on the same object-context features, isotonic calibration, Bayes "
                f"intervention rule and cost model ($c={BASE_C}$, $e={BASE_E}$); hyperparameters fixed a priori. "
                "PR-AUC calib.\\ = raw PR-AUC on the calibration fold (the selection criterion). Saving = normalised "
                f"saving; the best tuned rule reaches {df['uniform_rule_saving'].iloc[0]:.3f} (uniform) and "
                f"{df['value_rule_saving'].iloc[0]:.3f} (value). Diff.\\ = learner minus rule in cost per 1,000 items; "
                "* marks 95\\% intervals (paired bootstrap over purchasing documents) that exclude zero.",
                "tab:ensembles", synthetic, "llrrrrrrr")


def main(log, out_dir, horizon=90, B=300, cases=None, synthetic=None):
    out = Path(out_dir)
    for sub in ("results", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if cases is None:
        ev, q = load_log(log)
        cases = build_cases(ev, BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"]))
        synthetic = q["synthetic"]
    split = chrono_split(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    register_test_clusters(te)
    num, cat = feature_sets(cases)["object"]
    y = te["y"].values
    rules = {r: best_rule_cost(tr, ca, te, r) for r in ("uniform", "value")}
    rows = []
    for kind, name, family in LEARNERS:
        t = time.time()
        m = Calibrated(make_model(kind, num, cat), num, cat).fit(tr).calibrate(ca)
        p = m.proba(te)
        met = pred_metrics(y, p)
        rec = {"learner": name, "family": family, "calib_pr_auc_raw": average_precision_score(ca["y"], m.raw(ca)),
               "roc_auc": met["roc_auc"], "pr_auc": met["pr_auc"], "brier": met["brier"], "ece": met["ece"],
               "fit_seconds": time.time() - t}
        for regime in ("uniform", "value"):
            rule, Cte = rules[regime]
            ml = realised_cost(p_bayes(p, Cte, BASE_C, BASE_E), y, Cte, BASE_C, BASE_E)
            never = realised_cost(p_never(len(y)), y, Cte, BASE_C, BASE_E).mean()
            orac = realised_cost(p_oracle(y, Cte, BASE_C, BASE_E), y, Cte, BASE_C, BASE_E).mean()
            pb = paired_bootstrap(ml, rule, B=B)
            rec.update({f"{regime}_saving": normalised_saving(ml.mean(), never, orac),
                        f"{regime}_rule_saving": normalised_saving(rule.mean(), never, orac),
                        f"{regime}_diff": 1000 * pb["diff"], f"{regime}_lo": 1000 * pb["lo"],
                        f"{regime}_hi": 1000 * pb["hi"]})
        rows.append(rec)
        print(f"{name:22s} PR-AUC {met['pr_auc']:.3f}  saving uniform {rec['uniform_saving']:.3f}  "
              f"value {rec['value_saving']:.3f}  ({rec['fit_seconds']:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results/ensembles.csv", index=False)

    write_ensembles_table(df, out, bool(synthetic))
    return df


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--table-only":   # rebuild the table from the saved csv
        o = Path(sys.argv[2]); write_ensembles_table(pd.read_csv(o / "results/ensembles.csv"), o, False)
        raise SystemExit
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90); ap.add_argument("--B", type=int, default=300)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B)
