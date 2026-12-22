"""Correction types: horizon coverage, composition, savings by type, type-specific effectiveness

1. Coverage. The paper's lag CDF F is conditional on a lag of at most H, so F(60) = 0.91 says
   nothing about corrections after H. Here, for items whose follow-up of W_LONG days is fully
   observed, the share of each type's correction events that occur within 30, 60, 90 and 120
   days of item creation is computed among all its events within W_LONG days.
2. Composition. Among items with a correction within H (the positives), the share that has each
   type, the share for which it is the only type, and the number of types per item.
3. Savings by type. For the main ML policy, the best tuned rule and the transparent
   expected-loss rule at the base case, the rework cost each policy prevents (a_i * e * y_i * C_i)
   is split over the correction types of the item (equally when an item has several), next to
   the intervention cost it spends.
4. Type-specific effectiveness. A pre-check at creation can plausibly prevent price and quantity
   errors, but less plausibly a cancelled goods or invoice receipt or a payment block. Scenarios
   keep e = 0.5 for price and quantity changes and set e to 0.5, 0.25 or 0 for the other types;
   an item's effectiveness is the mean over its correction types. Policies cannot know the type
   in advance, so ML and expected-loss rules use the mean effectiveness of positive training
   items; rule thresholds are tuned on the calibration fold with the item-level effectiveness.

usage: python -m p2p.outcome_types <log> <out dir> [--horizon 90] [--B 300] [--long 270]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .build import OUTCOMES, REWORK_PRICE_QTY, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, chrono_split, make_model
from .policies import (bootstrap_unit, normalised_saving, p_bayes, p_never, paired_bootstrap,
                       realised_cost, register_test_clusters, tune_threshold)
from .run import BASE_C, BASE_E, EL_RULE, Ctx, best_rule, fmt, write_table

TYPES = list(OUTCOMES["correction"])
SHORT = {"Change Price": "price", "Change Quantity": "quantity", "Cancel Invoice Receipt": "invoice cancel",
         "Cancel Goods Receipt": "GR cancel", "Set Payment Block": "payment block"}
LAGS = (30, 60, 90, 120)
E_OTHER = (BASE_E, BASE_E / 2, 0.0)


def type_events(ev, cases):
    """Correction events of in-sample items with their lag in days after item creation."""
    t0 = cases.set_index("case_id")["t0"]
    x = ev[ev["activity"].isin(TYPES) & ev["case"].isin(t0.index)][["case", "activity", "ts"]].copy()
    x["lag"] = (x["ts"].values - t0.loc[x["case"]].values) / np.timedelta64(1, "D")
    return x[x["lag"] > 0]


def coverage(x, cases, log_end, H, w_long):
    t0 = cases.set_index("case_id")["t0"]
    long_items = t0.index[t0 + pd.Timedelta(days=w_long) <= log_end]
    xl = x[x["case"].isin(long_items) & (x["lag"] <= w_long)]
    rows = []
    for a in TYPES + ["All correction types"]:
        d = xl if a == "All correction types" else xl[xl["activity"] == a]
        dh = x[(x["lag"] <= H)] if a == "All correction types" else x[(x["activity"] == a) & (x["lag"] <= H)]
        rec = {"type": a, "items_with_long_followup": len(long_items), "events_within_long": len(d),
               "median_lag_days": float(d["lag"].median()) if len(d) else np.nan,
               "conditional_share_60_of_H": float((dh["lag"] <= 60).mean()) if len(dh) else np.nan}
        for L in LAGS:
            rec[f"share_within_{L}"] = float((d["lag"] <= L).mean()) if len(d) else np.nan
        rows.append(rec)
    # item level: first correction within H among items corrected within w_long
    first = xl.groupby("case")["lag"].min()
    rows.append({"type": "Items (first correction)", "items_with_long_followup": len(long_items),
                 "events_within_long": len(first), "median_lag_days": float(first.median()) if len(first) else np.nan,
                 "conditional_share_60_of_H": np.nan,
                 **{f"share_within_{L}": float((first <= L).mean()) if len(first) else np.nan for L in LAGS}})
    return pd.DataFrame(rows)


def type_matrix(x, cases, H):
    """Item x type indicators for corrections within H; rows follow cases."""
    xh = x[x["lag"] <= H]
    m = pd.crosstab(xh["case"], xh["activity"]).gt(0).astype(int)
    m = m.reindex(index=cases["case_id"].values, columns=TYPES, fill_value=0)
    return m


def composition(M, y):
    pos = M[y == 1]
    k = pos.sum(axis=1)
    rows = []
    for a in TYPES:
        rows.append({"type": a, "share_of_positives": float(pos[a].mean()),
                     "only_type_share_of_positives": float(((pos[a] == 1) & (k == 1)).mean())})
    rows.append({"type": "price or quantity", "share_of_positives": float(pos[list(REWORK_PRICE_QTY)].max(axis=1).mean()),
                 "only_type_share_of_positives": float((pos[[t for t in TYPES if t not in REWORK_PRICE_QTY]].sum(axis=1) == 0).mean())})
    rows.append({"type": "two or more types", "share_of_positives": float((k >= 2).mean()),
                 "only_type_share_of_positives": np.nan})
    return pd.DataFrame(rows)


def item_effectiveness(M, e_pq, e_other):
    e_type = np.array([e_pq if t in REWORK_PRICE_QTY else e_other for t in TYPES])
    k = M.values.sum(axis=1)
    e_i = np.where(k > 0, (M.values * e_type).sum(axis=1) / np.maximum(k, 1), np.nan)
    return e_i


def main(log, out_dir, horizon=90, B=300, w_long=270, ev=None, q=None):
    out = Path(out_dir)
    for sub in ("results", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if ev is None:
        ev, q = load_log(log)
    synthetic = bool(q["synthetic"])
    cfg = BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"])
    cases = build_cases(ev, cfg)
    log_end = pd.Timestamp(cfg.report["log_end_used"])
    x = type_events(ev, cases)

    cov = coverage(x, cases, log_end, horizon, w_long)
    cov.to_csv(out / "results/outcome_coverage.csv", index=False)
    M_all = type_matrix(x, cases, horizon)
    comp = composition(M_all, cases["y"].values)
    comp.to_csv(out / "results/outcome_composition.csv", index=False)

    # ---- models, as in the main analysis (selection on the calibration fold) ----
    split = chrono_split(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    register_test_clusters(te)
    unit = bootstrap_unit()
    fsets = feature_sets(cases)
    preds = {}
    for fs, (num, cat) in fsets.items():
        for kind in ("logreg", "lgbm"):
            key = f"{'LR' if kind == 'logreg' else 'GBM'}-{fs}"
            m = Calibrated(make_model(kind, num, cat), num, cat).fit(tr).calibrate(ca)
            preds[key] = {"te": m.proba(te), "ca_raw": m.raw(ca)}
    cal_ap = {k: average_precision_score(ca["y"].values, v["ca_raw"]) for k, v in preds.items()}
    MAIN = max(cal_ap, key=cal_ap.get)
    p = preds[MAIN]["te"]
    Mi = M_all.set_axis(cases.index)
    M_tr, M_ca, M_te = Mi.loc[tr.index], Mi.loc[ca.index], Mi.loc[te.index]
    yte = te["y"].values

    # ---- 3. savings by type at the base case ----
    sb = []
    w_te = M_te.values / np.maximum(M_te.values.sum(axis=1, keepdims=True), 1)
    for regime in ("uniform", "value"):
        ctx = Ctx(split, fsets, regime)
        Cte, Cca = ctx.C["te"], ctx.C["ca"]
        br = best_rule(ctx, BASE_C, BASE_E)
        col = "value" if br == "Rule: order value" else "vendor_hist_rate"
        t = tune_threshold(ca[col].values, ctx.y["ca"], Cca, BASE_C, BASE_E)
        acts = {f"ML-Bayes {MAIN}": p_bayes(p, Cte, BASE_C, BASE_E), br: te[col].values >= t,
                EL_RULE: p_bayes(ctx.vrisk["te"], Cte, BASE_C, BASE_E)}
        for name, a in acts.items():
            prevented = a * BASE_E * yte * Cte
            rec = {"regime": regime, "policy": name, "intervention_rate": float(a.mean()),
                   "intervention_cost_per_1000": 1000 * BASE_C * a.mean(),
                   "prevented_per_1000": 1000 * prevented.mean(),
                   "net_saving_per_1000": 1000 * (prevented.mean() - BASE_C * a.mean())}
            by_type = (prevented[:, None] * w_te).sum(axis=0) / len(yte) * 1000
            for tname, v in zip(TYPES, by_type):
                rec[f"prevented_{SHORT[tname]}_per_1000"] = float(v)
                rec[f"share_{SHORT[tname]}"] = float(v / max(prevented.mean() * 1000, 1e-12))
            sb.append(rec)
    sb = pd.DataFrame(sb)
    sb.to_csv(out / "results/saving_by_type.csv", index=False)

    # ---- 4. type-specific effectiveness ----
    te_rows = []
    for e_other in E_OTHER:
        e_tr = item_effectiveness(M_tr, BASE_E, e_other)
        e_bar = float(np.nanmean(e_tr[tr["y"].values == 1]))
        e_ca = np.nan_to_num(item_effectiveness(M_ca, BASE_E, e_other), nan=e_bar)
        e_te = np.nan_to_num(item_effectiveness(M_te, BASE_E, e_other), nan=e_bar)
        for regime in ("uniform", "value"):
            ctx = Ctx(split, fsets, regime)
            Cte, Cca, yca = ctx.C["te"], ctx.C["ca"], ctx.y["ca"]
            cost = lambda a: realised_cost(a, yte, Cte, BASE_C, e_te)       # noqa: E731
            best = None
            for col, name in (("value", "Rule: order value"), ("vendor_hist_rate", "Rule: vendor history")):
                t = tune_threshold(ca[col].values, yca, Cca, BASE_C, e_ca)
                cc = realised_cost(ca[col].values >= t, yca, Cca, BASE_C, e_ca).mean()
                if best is None or cc < best[0]:
                    best = (cc, name, te[col].values >= t)
            never = cost(p_never(len(yte)))
            orac = cost((yte == 1) & (e_te * Cte > BASE_C))
            ml = cost(p_bayes(p, Cte, BASE_C, e_bar))
            el = cost(p_bayes(ctx.vrisk["te"], Cte, BASE_C, e_bar))
            rule = cost(best[2])
            pb, pe = paired_bootstrap(ml, rule, B=B), paired_bootstrap(ml, el, B=B)
            nv, oc = never.mean(), orac.mean()
            te_rows.append({"e_price_qty": BASE_E, "e_other": e_other, "e_mean_positive_train": e_bar,
                            "regime": regime, "best_rule": best[1],
                            "ml_saving": normalised_saving(ml.mean(), nv, oc),
                            "rule_saving": normalised_saving(rule.mean(), nv, oc),
                            "el_saving": normalised_saving(el.mean(), nv, oc),
                            "ml_vs_rule": 1000 * pb["diff"], "ml_vs_rule_lo": 1000 * pb["lo"],
                            "ml_vs_rule_hi": 1000 * pb["hi"], "ml_vs_el": 1000 * pe["diff"],
                            "ml_vs_el_lo": 1000 * pe["lo"], "ml_vs_el_hi": 1000 * pe["hi"]})
    tef = pd.DataFrame(te_rows)
    tef.to_csv(out / "results/type_effectiveness.csv", index=False)
    write_tables(cov, comp, sb, tef, MAIN, horizon, w_long, unit, out, synthetic)
    return cov, comp, sb, tef


def write_tables(cov, comp, sb, tef, MAIN, horizon, w_long, unit, out, synthetic):
    pct = lambda x: "--" if pd.isna(x) else f"{100 * x:.0f}%"             # noqa: E731  (cells are escaped)
    c = cov.set_index("type")
    cm = comp.set_index("type")
    tab = pd.DataFrame({
        "Correction type": [SHORT.get(t, t) for t in c.index],
        "Events": [f"{int(v):,}" for v in c["events_within_long"]],
        "Median lag (days)": c["median_lag_days"].map(lambda v: fmt(v, 1)),
        **{f"Within {L} d": c[f"share_within_{L}"].map(pct) for L in LAGS},
        "Share of positives": [pct(cm.loc[t, "share_of_positives"]) if t in cm.index else "--" for t in c.index],
        "Only type": [pct(cm.loc[t, "only_type_share_of_positives"]) if t in cm.index else "--" for t in c.index],
    })
    write_table(tab, out / "tables/tab_outcome_coverage.tex",
                f"Timing and composition of corrections. Timing uses items whose first {w_long} days after creation are "
                f"fully observed ({int(c['items_with_long_followup'].iloc[0]):,} items) and gives the share of each type's "
                f"events within $L$ days among all its events within {w_long} days, so it is not conditional on the "
                f"{horizon}-day horizon; the last row counts each item's first correction. Composition: among items with "
                f"a correction within {horizon} days, the share with each type and the share for which it is the only type. "
                f"{100 * cm.loc['two or more types', 'share_of_positives']:.0f}\\% of positives have two or more types.",
                "tab:outcome_coverage", synthetic, "lrrrrrrrr")

    sbt = pd.DataFrame({
        "Regime": sb["regime"], "Policy": sb["policy"].str.replace("ML-Bayes ", "ML ").str.replace("Rule: ", ""),
        "Intervention rate": sb["intervention_rate"].map(pct),
        "Prevented": sb["prevented_per_1000"].map(lambda v: fmt(v, 1)),
        "Check cost": sb["intervention_cost_per_1000"].map(lambda v: fmt(v, 1)),
        **{f"{SHORT[t]}": sb[f"share_{SHORT[t]}"].map(pct) for t in TYPES}})
    write_table(sbt, out / "tables/tab_saving_by_type.tex",
                f"Rework cost prevented by each policy and its split over correction types (base case $c={BASE_C}$, "
                f"$e={BASE_E}$, cost per 1,000 items). The prevented cost of an item is split equally over its correction "
                "types within the horizon. Net saving = prevented minus check cost.",
                "tab:saving_by_type", synthetic, "llrrr" + "r" * len(TYPES))

    def cell(d, lo, hi):
        return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"
    tt = pd.DataFrame({
        "$e$ other types": tef["e_other"].map(lambda v: fmt(v, 2)), "Regime": tef["regime"],
        "Mean $e$": tef["e_mean_positive_train"].map(lambda v: fmt(v, 2)),
        "Best rule": tef["best_rule"].str.replace("Rule: ", ""),
        "Saving rule": tef["rule_saving"].map(fmt), "Saving EL rule": tef["el_saving"].map(fmt),
        f"Saving {MAIN}": tef["ml_saving"].map(fmt),
        "ML minus rule [95% CI]": [cell(*v) for v in zip(tef["ml_vs_rule"], tef["ml_vs_rule_lo"], tef["ml_vs_rule_hi"])],
        "ML minus EL rule [95% CI]": [cell(*v) for v in zip(tef["ml_vs_el"], tef["ml_vs_el_lo"], tef["ml_vs_el_hi"])]})
    write_table(tt, out / "tables/tab_type_effectiveness.tex",
                f"Type-specific effectiveness ($c={BASE_C}$). A pre-check prevents a share $e={BASE_E}$ of price and "
                "quantity corrections and the stated share of receipt cancellations and payment blocks; an item's "
                "effectiveness is the mean over its correction types. Policies use the mean effectiveness of positive "
                "training items (Mean $e$), because the type is unknown at creation. Differences in cost per 1,000 "
                f"items; 95\\% intervals from a paired bootstrap over {unit}.",
                "tab:type_effectiveness", synthetic, "llrlrrrrr")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90); ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--long", type=int, default=270)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B, a.long)
