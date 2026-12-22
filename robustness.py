"""Robustness suite: the main base-case comparison re-run under alternative
specifications. Each variant rebuilds the dataset and refits both object-context
learners; the cost comparison uses c = 0.1, e = 0.5.

usage: python -m p2p.robustness <log> <out dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .build import OUTCOMES, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, chrono_split, make_model, pred_metrics
from .policies import (bootstrap_unit, cost_ref, register_test_clusters, normalised_saving, p_bayes, p_never, p_oracle, paired_bootstrap, realised_cost,
                       rework_cost, tune_threshold)
from .run import BASE_C, BASE_E, fmt, write_table

PREFIX = ["n_prefix_events", "has_requisition", "has_srm", "prefix_span_days"]

VARIANTS = [
    # name, build kwargs, drop features, seed
    ("Main specification", {}, [], 0),
    ("History features v1 (cumulative, pre-specified)", {"history": "cumulative"}, [], 0),
    ("Without prefix / requisition features", {}, PREFIX, 0),
    ("Outcome: price and quantity changes only", {"rework": OUTCOMES["price_qty"]}, [], 0),
    ("Outcome: broad (incl. payment-block release)", {"rework": OUTCOMES["broad"]}, [], 0),
    ("Horizon 120 days", {"horizon_days": 120}, [], 0),
    ("GBM seed 1", {}, [], 1),
    ("GBM seed 2", {}, [], 2),
]


def evaluate(cases, drop, seed, B):
    split = chrono_split(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    register_test_clusters(te)
    num, cat = feature_sets(cases)["object"]
    num = [f for f in num if f not in drop]
    rows = []
    for kind, lab in (("logreg", "LR-object"), ("lgbm", "GBM-object")):
        if seed and kind == "logreg":
            continue
        m = Calibrated(make_model(kind, num, cat, seed=seed), num, cat).fit(tr).calibrate(ca)
        p = m.proba(te)
        met = pred_metrics(te["y"].values, p)
        rec = {"model": lab, "roc_auc": met["roc_auc"], "pr_auc": met["pr_auc"], "ece": met["ece"],
               "pos_rate_test": te["y"].mean(), "n_test": len(te)}
        for regime in ("uniform", "value"):
            ref = cost_ref(tr, regime)
            Cte, Cca = rework_cost(te, regime, ref), rework_cost(ca, regime, ref)
            y, yca = te["y"].values, ca["y"].values
            best = None
            for col in ("value", "vendor_hist_rate"):
                t = tune_threshold(ca[col].values, yca, Cca, BASE_C, BASE_E)
                cc = realised_cost(ca[col].values >= t, yca, Cca, BASE_C, BASE_E).mean()
                if best is None or cc < best[0]:
                    best = (cc, col, t)
            rule = realised_cost(te[best[1]].values >= best[2], y, Cte, BASE_C, BASE_E)
            ml = realised_cost(p_bayes(p, Cte, BASE_C, BASE_E), y, Cte, BASE_C, BASE_E)
            never = realised_cost(p_never(len(y)), y, Cte, BASE_C, BASE_E).mean()
            orac = realised_cost(p_oracle(y, Cte, BASE_C, BASE_E), y, Cte, BASE_C, BASE_E).mean()
            pb = paired_bootstrap(ml, rule, B=B)
            rec.update({f"{regime}_ml_saving": normalised_saving(ml.mean(), never, orac),
                        f"{regime}_rule_saving": normalised_saving(rule.mean(), never, orac),
                        f"{regime}_rule": best[1],
                        f"{regime}_diff": 1000 * pb["diff"], f"{regime}_lo": 1000 * pb["lo"],
                        f"{regime}_hi": 1000 * pb["hi"]})
        rows.append(rec)
    return rows


SHORT = {
    "Main specification": "Main",
    "History features v1 (cumulative, pre-specified)": "v1 cumulative history",
    "Without prefix / requisition features": "No prefix features",
    "Outcome: price and quantity changes only": "Outcome: price/qty",
    "Outcome: broad (incl. payment-block release)": "Outcome: broad",
    "Horizon 120 days": "Horizon 120 d",
    "GBM seed 1": "Seed 1", "GBM seed 2": "Seed 2",
}


def write_robustness_table(df, out, synthetic):
    def cell(d, lo, hi):
        return f"{d:+.1f}" + ("*" if (hi < 0 or lo > 0) else "")

    tab = pd.DataFrame({
        "Variant": df["variant"].map(lambda v: SHORT.get(v, v)), "Model": df["model"].str.replace("-object", ""),
        "Rate": df["pos_rate_test"].map(lambda x: f"{100 * x:.1f}%"),
        "PR-AUC": df["pr_auc"].map(fmt),
        "Saving ML/rule (unif.)": [f"{a:.3f}/{b:.3f}" for a, b in zip(df["uniform_ml_saving"], df["uniform_rule_saving"])],
        "Diff. (unif.)": [cell(d, l, h) for d, l, h in zip(df["uniform_diff"], df["uniform_lo"], df["uniform_hi"])],
        "Saving ML/rule (value)": [f"{a:.3f}/{b:.3f}" for a, b in zip(df["value_ml_saving"], df["value_rule_saving"])],
        "Diff. (value)": [cell(d, l, h) for d, l, h in zip(df["value_diff"], df["value_lo"], df["value_hi"])],
    })
    write_table(tab, out / "tables/tab_robustness.tex",
                f"Robustness of the base-case comparison ($c={BASE_C}$, $e={BASE_E}$). Rate = test-fold outcome rate; "
                "Saving = normalised saving of the ML Bayes policy and of the best tuned business rule; Diff. = ML minus "
                "rule in cost per 1,000 items, * when the 95\\% interval (paired bootstrap over purchasing documents) "
                "excludes zero. v1 = the "
                "pre-specified cumulative history features; Seed = GBM random seed; LR = logistic regression; "
                "GBM = gradient boosting; all models use object-context features.",
                "tab:robustness", synthetic, "llrrrrrr")


def main(log, out_dir, B=300):
    out = Path(out_dir)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    ev, q = load_log(log)
    rows = []
    for name, kw, drop, seed in VARIANTS:
        cfg = BuildConfig(**kw)
        cases = build_cases(ev, cfg)
        for r in evaluate(cases, drop, seed, B):
            rows.append({"variant": name, **r})
            print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results/robustness.csv", index=False)

    write_robustness_table(df, out, q["synthetic"])
    (out / "results/robustness_manifest.json").write_text(json.dumps({"B": B, "variants": [v[0] for v in VARIANTS]}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--table-only":   # rebuild table from saved csv
        o = Path(sys.argv[2])
        write_robustness_table(pd.read_csv(o / "results/robustness.csv"), o, False)
    else:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300)
