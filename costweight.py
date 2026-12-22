"""Cost-weighted training baseline (example-dependent cost-sensitive learning).

The main analysis trains on unweighted labels and builds costs into the decision
afterwards (Bayes rule p * e * C_i > c). A common alternative trains the model with
example weights proportional to the correction cost C_i, so that the learner itself
concentrates on expensive items. This module compares the two in the value-weighted
regimes (with uniform costs every weight is 1 and the variants coincide).

Variants per learner (object features, base case c = 0.1, e = 0.5):
  * post-hoc   : unweighted model, isotonic calibration, Bayes rule      (main analysis)
  * weighted   : weights ~ C_i, isotonic calibration on the (unweighted) calibration
                 fold, Bayes rule
  * weighted-T : weights ~ C_i, raw score x C_i ranked, threshold tuned on the
                 calibration fold

usage: python -m p2p.costweight <log> <out dir> [--B 300]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .build import OUTCOMES, BuildConfig, build_cases, feature_sets
from .ensembles import best_rule_cost
from .load import load_log
from .models import Calibrated, chrono_split, make_model
from .policies import (cost_ref, normalised_saving, p_bayes, p_never, p_oracle, paired_bootstrap,
                       realised_cost, register_test_clusters, rework_cost, tune_threshold)
from .run import BASE_C, BASE_E, fmt, write_table

REGIMES = [("value_log", "$1+\\log(1+v)$"), ("value", "$\\sqrt{1+v}$ (main)"), ("value_linear", "$1+v$")]
LEARNERS = [("lgbm", "GBM"), ("logreg", "LR")]


class Weighted(Calibrated):
    """Calibrated model trained with example weights (passed to the final estimator)."""

    def fit_weighted(self, train: pd.DataFrame, w: np.ndarray, y="y"):
        self.model.fit(train[self.cols], train[y], clf__sample_weight=w)
        return self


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
    y, yca = te["y"].values, ca["y"].values

    base = {k: Calibrated(make_model(k, num, cat), num, cat).fit(tr).calibrate(ca) for k, _ in LEARNERS}
    rows = []
    for regime, label in REGIMES:
        ref = cost_ref(tr, regime)
        Ctr, Cca, Cte = (rework_cost(d, regime, ref) for d in (tr, ca, te))
        rule, _ = best_rule_cost(tr, ca, te, regime)
        never = realised_cost(p_never(len(y)), y, Cte, BASE_C, BASE_E).mean()
        orac = realised_cost(p_oracle(y, Cte, BASE_C, BASE_E), y, Cte, BASE_C, BASE_E).mean()
        for kind, lname in LEARNERS:
            t = time.time()
            post = realised_cost(p_bayes(base[kind].proba(te), Cte, BASE_C, BASE_E), y, Cte, BASE_C, BASE_E)
            wm = Weighted(make_model(kind, num, cat), num, cat).fit_weighted(tr, Ctr / Ctr.mean()).calibrate(ca)
            wcal = realised_cost(p_bayes(wm.proba(te), Cte, BASE_C, BASE_E), y, Cte, BASE_C, BASE_E)
            thr = tune_threshold(wm.raw(ca) * Cca, yca, Cca, BASE_C, BASE_E)
            wthr = realised_cost(wm.raw(te) * Cte >= thr, y, Cte, BASE_C, BASE_E)
            for variant, cost in (("post-hoc (main)", post), ("weighted, Bayes", wcal),
                                  ("weighted, tuned threshold", wthr)):
                vr = paired_bootstrap(cost, rule, B=B)
                vp = paired_bootstrap(cost, post, B=B) if variant != "post-hoc (main)" else None
                rows.append({"regime": regime, "regime_label": label, "learner": lname, "variant": variant,
                             "cost_per_1000": 1000 * cost.mean(),
                             "saving": normalised_saving(cost.mean(), never, orac),
                             "rule_saving": normalised_saving(rule.mean(), never, orac),
                             "vs_rule": 1000 * vr["diff"], "vs_rule_lo": 1000 * vr["lo"], "vs_rule_hi": 1000 * vr["hi"],
                             "vs_post": np.nan if vp is None else 1000 * vp["diff"],
                             "vs_post_lo": np.nan if vp is None else 1000 * vp["lo"],
                             "vs_post_hi": np.nan if vp is None else 1000 * vp["hi"]})
            print(f"{regime:12s} {lname}: post {post.mean()*1000:.2f}  weighted {wcal.mean()*1000:.2f}  "
                  f"weighted-T {wthr.mean()*1000:.2f}  rule {rule.mean()*1000:.2f}  ({time.time()-t:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results/costweight.csv", index=False)
    write_costweight_table(df, out, bool(synthetic))
    return df


def write_costweight_table(df, out, synthetic):
    def ci(d, lo, hi):
        if pd.isna(d):
            return "reference"
        return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"

    g = df[df["learner"] == "GBM"]
    tab = pd.DataFrame({
        "Cost shape": g["regime_label"],
        "Training and decision": g["variant"],
        "Saving": g["saving"].map(fmt),
        "vs. post-hoc [95% CI]": [ci(d, l, h) for d, l, h in zip(g["vs_post"], g["vs_post_lo"], g["vs_post_hi"])],
        "vs. best rule [95% CI]": [ci(d, l, h) for d, l, h in zip(g["vs_rule"], g["vs_rule_lo"], g["vs_rule_hi"])],
    })
    write_table(tab, out / "tables/tab_costweight.tex",
                f"Cost-weighted training versus post-hoc cost-sensitive decisions (GBM-object, $c={BASE_C}$, "
                f"$e={BASE_E}$, value-weighted costs). Post-hoc: unweighted model, isotonic calibration and Bayes rule "
                "(main analysis). Weighted: training weights proportional to $C_i$, then either isotonic calibration "
                "and Bayes rule, or a threshold on score $\\times C_i$ tuned on the calibration fold. Saving = "
                "normalised saving; differences in cost per 1,000 items with 95\\% intervals from a paired bootstrap "
                "over purchasing documents; negative = cheaper.",
                "tab:costweight", synthetic, "llrrr")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--table-only":
        o = Path(sys.argv[2]); write_costweight_table(pd.read_csv(o / "results/costweight.csv"), o, False)
        raise SystemExit
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90); ap.add_argument("--B", type=int, default=300)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B)
