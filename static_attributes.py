"""Static case attributes: inventory, evidence from the log, and ablation.

The case attributes of BPIC 2019 are the values at extraction time. If any of them was edited
after the purchase-order item was created, its final value could carry information from after
the decision point. The automated leakage test cannot detect this, because it truncates events,
not attribute values. This module bounds the problem instead:

1. Inventory: every categorical case attribute used as a feature, its number of levels, and a
   classification as document-header (fixed when the document is created in standard ERP
   practice) or item-level (editable in principle before goods receipt). The classification is a
   stated assumption, listed in ATTRIBUTE_CLASS, and should be checked by the authors.
2. Evidence from the log: every activity whose name starts with "Change", with its count, so the
   paper can state which attributes the logged changes touch.
3. Consistency: among purchasing documents whose items were created on different days, the share
   in which each header-level attribute takes one value across all items.
4. Ablation: the base case (both cost regimes, ML against the best tuned rule and the
   expected-loss rule) and the grid counts, re-run (a) without the item-level attributes and
   (b) without any categorical attribute. If the conclusions hold, residual leakage through these
   attributes cannot be what drives them.

usage: python -m p2p.static_attributes <log> <out dir> [--horizon 90] [--B 300]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .build import CAT_COLS, OUTCOMES, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, chrono_split, make_model, pred_metrics
from .policies import bootstrap_unit, normalised_saving, paired_bootstrap, register_test_clusters
from .run import BASE_C, BASE_E, C_GRID, E_GRID, EL_RULE, Ctx, best_rule, evaluate_policies, fmt, write_table

# Assumption to be confirmed by the authors (standard SAP MM semantics; the data owner does not
# name the source system).
ATTRIBUTE_CLASS = {
    "company": "header", "doc_type": "header", "doc_category": "header", "source": "header",
    "item_category": "item", "item_type": "item", "goods_receipt": "item", "gr_based_iv": "item",
    "spend_area": "item", "sub_spend_area": "item", "spend_class": "item",
}
VARIANTS = [("All attributes (main)", []),
            ("Without item-level attributes", [c for c, k in ATTRIBUTE_CLASS.items() if k == "item"]),
            ("Without any categorical attribute", list(ATTRIBUTE_CLASS))]


def inventory(cases, ev):
    rows = [{"attribute": c, "class": ATTRIBUTE_CLASS.get(c, "unclassified"), "levels": int(cases[c].nunique())}
            for c in CAT_COLS if c in cases]
    changes = (ev.loc[ev["activity"].str.startswith("Change", na=False), "activity"]
               .value_counts().rename_axis("activity").reset_index(name="events"))
    return pd.DataFrame(rows), changes


def consistency(cases):
    if "purch_doc" not in cases:
        return pd.DataFrame()
    day = cases["t0"].dt.normalize()
    multi = cases.groupby("purch_doc")["t0"].transform(lambda s: s.dt.normalize().nunique()) > 1
    d = cases[multi]
    rows = []
    for c in [c for c in CAT_COLS if c in cases] + ["vendor"]:
        if c not in d:
            continue
        one = d.groupby("purch_doc")[c].nunique() == 1
        rows.append({"attribute": c, "class": ATTRIBUTE_CLASS.get(c, "header" if c == "vendor" else ""),
                     "documents_items_on_several_days": int(d["purch_doc"].nunique()),
                     "share_single_value": float(one.mean()) if len(one) else np.nan})
    _ = day
    return pd.DataFrame(rows)


def evaluate(cases, drop, B):
    split = chrono_split(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    register_test_clusters(te)
    fsets = feature_sets(cases)
    num, cat = fsets["object"]
    cat = [c for c in cat if c not in drop]
    fs = {"object": (num, cat)}
    preds = {}
    for kind, key in (("logreg", "LR-object"), ("lgbm", "GBM-object")):
        m = Calibrated(make_model(kind, num, cat), num, cat).fit(tr).calibrate(ca)
        preds[key] = {"te_raw": m.raw(te), "te_cal": m.proba(te), "ca_raw": m.raw(ca), "ca_cal": m.proba(ca)}
    rows = []
    for key in preds:
        met = pred_metrics(te["y"].values, preds[key]["te_cal"])
        rec = {"model": key, "calib_pr_auc_raw": average_precision_score(ca["y"], preds[key]["ca_raw"]),
               "test_pr_auc": met["pr_auc"]}
        for regime in ("uniform", "value"):
            ctx = Ctx(split, fs, regime)
            pol = evaluate_policies(ctx, {key: preds[key]}, BASE_C, BASE_E, key)
            br = best_rule(ctx, BASE_C, BASE_E)
            nv, oc = pol["No intervention"][1].mean(), pol["Oracle (perfect information)"][1].mean()
            ml = pol[f"ML-Bayes {key}"][1]
            pb, pe = paired_bootstrap(ml, pol[br][1], B=B), paired_bootstrap(ml, pol[EL_RULE][1], B=B)
            better = worse = 0
            for c in C_GRID:
                for e in E_GRID:
                    pg = evaluate_policies(ctx, {key: preds[key]}, c, e, key)
                    b = paired_bootstrap(pg[f"ML-Bayes {key}"][1], pg[best_rule(ctx, c, e)][1], B=max(B // 2, 100))
                    better += b["hi"] < 0
                    worse += b["lo"] > 0
            rec.update({f"{regime}_ml_saving": normalised_saving(ml.mean(), nv, oc),
                        f"{regime}_ml_vs_rule": 1000 * pb["diff"], f"{regime}_ml_vs_rule_lo": 1000 * pb["lo"],
                        f"{regime}_ml_vs_rule_hi": 1000 * pb["hi"],
                        f"{regime}_ml_vs_el": 1000 * pe["diff"], f"{regime}_ml_vs_el_lo": 1000 * pe["lo"],
                        f"{regime}_ml_vs_el_hi": 1000 * pe["hi"],
                        f"{regime}_grid_better": better, f"{regime}_grid_worse": worse})
        rows.append(rec)
    return rows


def main(log, out_dir, horizon=90, B=300, ev=None, q=None):
    out = Path(out_dir)
    for sub in ("results", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if ev is None:
        ev, q = load_log(log)
    synthetic = bool(q["synthetic"])
    cases = build_cases(ev, BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"]))
    inv, changes = inventory(cases, ev)
    cons = consistency(cases)
    inv.to_csv(out / "results/static_inventory.csv", index=False)
    changes.to_csv(out / "results/change_activities.csv", index=False)
    cons.to_csv(out / "results/static_consistency.csv", index=False)
    rows = []
    for name, drop in VARIANTS:
        for r in evaluate(cases, drop, B):
            rows.append({"variant": name, "dropped": ", ".join(drop), **r})
        print(name, "done", flush=True)
    abl = pd.DataFrame(rows)
    abl.to_csv(out / "results/static_ablation.csv", index=False)

    unit = bootstrap_unit()

    def cell(d, lo, hi):
        return f"{d:+.1f}" + ("*" if (hi < 0 or lo > 0) else "")
    tab = pd.DataFrame({
        "Variant": abl["variant"], "Model": abl["model"], "PR-AUC test": abl["test_pr_auc"].map(fmt),
        **{f"{lab} vs rule": [cell(*v) for v in zip(abl[f"{r}_ml_vs_rule"], abl[f"{r}_ml_vs_rule_lo"], abl[f"{r}_ml_vs_rule_hi"])]
           for r, lab in (("uniform", "Unif."), ("value", "Value"))},
        **{f"{lab} vs EL rule": [cell(*v) for v in zip(abl[f"{r}_ml_vs_el"], abl[f"{r}_ml_vs_el_lo"], abl[f"{r}_ml_vs_el_hi"])]
           for r, lab in (("uniform", "Unif."), ("value", "Value"))},
        "Grid cheaper/costlier unif.": [f"{a} / {b}" for a, b in zip(abl["uniform_grid_better"], abl["uniform_grid_worse"])],
        "Grid cheaper/costlier value": [f"{a} / {b}" for a, b in zip(abl["value_grid_better"], abl["value_grid_worse"])]})
    item = ", ".join(c.replace("_", " ") for c, k in ATTRIBUTE_CLASS.items() if k == "item")
    write_table(tab, out / "tables/tab_static_ablation.tex",
                "Sensitivity to static case attributes, whose values are those at extraction. Item-level attributes "
                f"({item}) could in principle have been edited after the item was created; the second variant drops "
                "them, the third drops every categorical attribute. Differences: Bayes policy minus best tuned rule or "
                f"expected-loss (EL) rule, cost per 1,000 items at $c={BASE_C}$, $e={BASE_E}$; * marks 95\\% intervals "
                f"(paired bootstrap over {unit}) that exclude zero. Grid: cells of the 24-cell grid in which the model "
                "is significantly cheaper / costlier than the best tuned rule.",
                "tab:static_ablation", synthetic, "llrrrrrrr")
    print(inv.to_string(index=False)); print(changes.to_string(index=False)); print(cons.to_string(index=False))
    return inv, changes, cons, abl


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90); ap.add_argument("--B", type=int, default=300)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B)
