"""Additional analyses prompted by the closest prior studies (pre-submission, December 2026).

1. Observed approval steps (cf. Shoush and Dumas 2022; Dasht Bozorgi et al. 2023, who estimate the
   effect of interventions recorded in the log). Does the log hold a step that could identify the
   effectiveness e of a pre-check? Candidates: a purchase requisition before the order item, SRM
   approval, order release and approval changes. Correction rates are compared like for like, within
   strata of company x document type x item category x spend area x order-value quintile.
2. Processing time of corrected items (cf. Berti et al. 2025, Table 6): days from order-item creation
   to the last cleared invoice and the number of non-correction events, corrected vs not corrected.
3. Cost of an unnecessary check (cf. the compensation cost of Fahrenkrog-Petersen et al. 2022): a check
   on an item that turns out not to need correction costs an extra k, so
       checked:   c + k (1 - y_i) + (1 - e) y_i C_i,      not checked: y_i C_i,
   and the Bayes rule becomes  p_i (e C_i + k) > c + k. Policies are re-tuned for every k.
4. Error-type measures (cf. Correa Bahnsen et al. 2015; Lima et al. 2025): check rate, share of checks
   that find a correction (precision), share of corrected items checked (recall), and the check rate
   by order-value quintile, at the base case.

usage: python -m p2p.review_extras <log> <out dir> [--horizon 90] [--B 2000]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import OUTCOMES, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, chrono_split, make_model
from .policies import (cost_ref, fit_risk_map, normalised_saving, paired_bootstrap, register_test_clusters,
                       rework_cost)
from .run import BASE_C, BASE_E, write_table

K_GRID = [0.0, 0.05, 0.10, 0.20]          # cost of an unnecessary check, relative to the mean correction cost
STRATA = ["company", "doc_type", "item_category", "spend_area", "vq"]


# ------------------------------------------------------------------ 1 and 2: descriptive checks on the log
def _first(ev, act):
    return ev.loc[ev["activity"] == act].groupby("case")["ts"].min()


def approval_steps(ev, cases, horizon):
    end = ev["ts"].max()
    d = cases[cases["t0"] <= end - pd.Timedelta(days=horizon)].set_index("case_id")   # fully observed horizon
    d["vq"] = pd.qcut(d["value"].rank(method="first"), 5, labels=False)
    corr = ev[ev["activity"].isin(OUTCOMES["correction"])].groupby("case")["ts"].min()
    t_corr = corr.reindex(d.index)
    steps = {"Purchase requisition before the order": ("Create Purchase Requisition Item", "before"),
             "SRM approval": ("SRM: Awaiting Approval", "any"),
             "Order release": ("Release Purchase Order", "any"),
             "Change of order approval": ("Change Approval for Purchase Order", "any")}
    rows = []
    for name, (act, when) in steps.items():
        t = _first(ev, act).reindex(d.index)
        flag = t.notna() & ((t <= d["t0"]) if when == "before" else True)
        d["_f"] = flag.values.astype(int)
        rec = {"step": name, "activity": act, "items_with_step": int(flag.sum()), "share": float(flag.mean()),
               "rate_with": float(d.loc[flag, "y"].mean()) if flag.any() else np.nan,
               "rate_without": float(d.loc[~flag, "y"].mean())}
        # timing: share of corrected items with the step whose first correction precedes the step
        both = flag & t_corr.notna()
        rec["share_step_after_first_correction"] = float((t[both] > t_corr[both]).mean()) if both.any() else np.nan
        s = d.groupby(STRATA + ["_f"])["y"].agg(["mean", "size"]).unstack("_f")
        if ("size", 1) in s.columns and ("size", 0) in s.columns:
            s = s.dropna()
            s = s[(s[("size", 1)] >= 20) & (s[("size", 0)] >= 20)]
        else:
            s = s.iloc[0:0]
        if len(s):
            w = s[("size", 1)]
            rec["strata"] = int(len(s)); rec["items_with_step_in_strata"] = int(w.sum())
            rec["adj_rate_with"] = float((s[("mean", 1)] * w).sum() / w.sum())
            rec["adj_rate_without"] = float((s[("mean", 0)] * w).sum() / w.sum())
            rec["adj_relative_change"] = rec["adj_rate_with"] / rec["adj_rate_without"] - 1
        else:
            rec.update(strata=0, items_with_step_in_strata=0, adj_rate_with=np.nan, adj_rate_without=np.nan,
                       adj_relative_change=np.nan)
        rows.append(rec)
    return pd.DataFrame(rows)


def processing_time(ev, cases, horizon):
    end = ev["ts"].max()
    d = cases[cases["t0"] <= end - pd.Timedelta(days=horizon)].set_index("case_id")
    d["vq"] = pd.qcut(d["value"].rank(method="first"), 5, labels=False)
    clear = ev.loc[ev["activity"] == "Clear Invoice"].groupby("case")["ts"].max()
    d = d.join(clear.rename("t_clear"), how="inner")
    d = d[d["t_clear"] > d["t0"]]
    d["y"] = d["y"].astype(int)
    d["days"] = (d["t_clear"] - d["t0"]).dt.total_seconds() / 86400
    other = ev[~ev["activity"].isin(OUTCOMES["correction"])].groupby("case").size()
    d["events_other"] = other.reindex(d.index).fillna(0).values
    out = {"items_with_cleared_invoice": int(len(d)), "share_corrected": float(d["y"].mean())}
    for y, lab in ((1, "corrected"), (0, "not_corrected")):
        g = d[d["y"] == y]
        out[f"median_days_{lab}"] = float(g["days"].median())
        out[f"median_noncorrection_events_{lab}"] = float(g["events_other"].median())
        out[f"mean_noncorrection_events_{lab}"] = float(g["events_other"].mean())
    m = d.groupby(STRATA + ["y"])["days"].agg(["median", "size"]).unstack("y").dropna()
    m = m[(m[("size", 1)] >= 20) & (m[("size", 0)] >= 20)]
    w = m[("size", 1)]
    out["strata"] = int(len(m)); out["corrected_items_in_strata"] = int(w.sum())
    out["stratified_median_ratio"] = float(np.average(m[("median", 1)] / m[("median", 0)], weights=w))
    e = d.groupby(STRATA + ["y"])["events_other"].mean().unstack("y").reindex(m.index)
    out["stratified_extra_noncorrection_events"] = float(np.average(e[1] - e[0], weights=w))
    return out


# ------------------------------------------------------------------ 3 and 4: policies
def cost_k(act, y, C, c, e, k):
    act = act.astype(bool)
    return np.where(act, c + k * (1 - y) + (1 - e) * y * C, y * C)


def bayes_k(p, C, c, e, k):
    return p * (e * C + k) > c + k


def tune_k(score_ca, y_ca, C_ca, c, e, k):
    grid = np.unique(np.quantile(score_ca, np.linspace(0, 1, 101)))
    best_t, best = np.inf, cost_k(np.zeros(len(y_ca), bool), y_ca, C_ca, c, e, k).mean()
    for t in grid:
        v = cost_k(score_ca >= t, y_ca, C_ca, c, e, k).mean()
        if v < best - 1e-12:
            best, best_t = v, t
    return best_t, best


def policies_k(tr, ca, te, p_ca, p_te, vrisk, regime, c, e, k):
    ref = cost_ref(tr, regime)
    Cca, Cte = rework_cost(ca, regime, ref), rework_cost(te, regime, ref)
    yca, yte = ca["y"].values, te["y"].values
    acts = {"No intervention": np.zeros(len(te), bool)}
    best = None
    for col, name in (("value", "Rule: order value"), ("vendor_hist_rate", "Rule: vendor history")):
        t, v = tune_k(ca[col].values, yca, Cca, c, e, k)
        if best is None or v < best[0]:
            best = (v, name, te[col].values >= t)
    acts["Best single-signal rule"] = best[2]
    acts["Expected-loss rule"] = bayes_k(vrisk, Cte, c, e, k)
    acts["ML policy (GBM)"] = bayes_k(p_te, Cte, c, e, k)
    acts["Oracle"] = (yte == 1) & (e * Cte > c)
    costs = {n: cost_k(a, yte, Cte, c, e, k) for n, a in acts.items()}
    return acts, costs, best[1], Cte


def main(log, out_dir, horizon=90, B=2000, ev=None, q=None):
    out = Path(out_dir)
    for sub in ("results", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if ev is None:
        ev, q = load_log(log)
    synthetic = bool(q["synthetic"])
    cases = build_cases(ev, BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"]))

    # 1 and 2
    appr = approval_steps(ev, cases, horizon)
    appr.to_csv(out / "results/approval_steps.csv", index=False)
    pt = processing_time(ev, cases, horizon)
    pd.Series(pt).to_json(out / "results/processing_time.json", indent=1)
    print(appr.to_string(index=False)); print(pt)

    # models: the paper's main learner (GBM, object context) and the expected-loss rule's vendor risk
    split = chrono_split(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    num, cat = feature_sets(cases)["object"]
    m = Calibrated(make_model("lgbm", num, cat), num, cat).fit(tr).calibrate(ca)
    p_ca, p_te = m.proba(ca), m.proba(te)
    iso = fit_risk_map(ca["vendor_hist_rate"].values, ca["y"].values)
    vrisk = iso.predict(te["vendor_hist_rate"].values)

    # 3: cost of an unnecessary check
    rows = []
    for regime in ("uniform", "value"):
        for k in K_GRID:
            acts, costs, rule_name, _ = policies_k(tr, ca, te, p_ca, p_te, vrisk, regime, BASE_C, BASE_E, k)
            never, orc = costs["No intervention"].mean(), costs["Oracle"].mean()
            rec = {"regime": regime, "k": k, "k_over_c": k / BASE_C, "best_rule": rule_name}
            for n in ("Best single-signal rule", "Expected-loss rule", "ML policy (GBM)"):
                rec[f"S {n}"] = normalised_saving(costs[n].mean(), never, orc)
                rec[f"check rate {n}"] = float(acts[n].mean())
            for unit in ("doc", "vendor"):
                register_test_clusters(te, unit)
                bt = paired_bootstrap(costs["ML policy (GBM)"], costs["Expected-loss rule"], B=B, seed=0)
                rec[f"GBM-EL per 1000 ({unit})"] = 1000 * bt["diff"]
                rec[f"lo ({unit})"], rec[f"hi ({unit})"] = 1000 * bt["lo"], 1000 * bt["hi"]
            rows.append(rec)
    kd = pd.DataFrame(rows)
    kd.to_csv(out / "results/unnecessary_check_cost.csv", index=False)

    # 4: error-type measures at the base case (k = 0)
    rows = []
    vq_te = pd.qcut(te["value"].rank(method="first"), 5, labels=False).values
    for regime in ("uniform", "value"):
        acts, costs, rule_name, Cte = policies_k(tr, ca, te, p_ca, p_te, vrisk, regime, BASE_C, BASE_E, 0.0)
        y = te["y"].values
        for n in ("Best single-signal rule", "Expected-loss rule", "ML policy (GBM)", "Oracle"):
            a = acts[n]
            rec = {"regime": regime, "policy": n, "check_rate": float(a.mean()),
                   "precision": float(y[a].mean()) if a.any() else np.nan,
                   "recall": float(a[y == 1].mean()),
                   "share_of_correction_cost_checked": float((Cte * y * a).sum() / (Cte * y).sum())}
            for qi in range(5):
                rec[f"check_rate_q{qi + 1}"] = float(a[vq_te == qi].mean())
            rows.append(rec)
    rows.append({"regime": "both", "policy": "positive rate by value quintile", "check_rate": float(te["y"].mean()),
                 **{f"check_rate_q{qi + 1}": float(te["y"].values[vq_te == qi].mean()) for qi in range(5)}})
    et = pd.DataFrame(rows)
    et.to_csv(out / "results/error_types.csv", index=False)
    print(kd.to_string(index=False)); print(et.to_string(index=False))

    # tables
    f = lambda x: f"{x:.3f}"
    t1 = pd.DataFrame({
        "Regime": kd["regime"], "k / c": kd["k_over_c"].map(lambda x: f"{x:.1f}"),
        "Best rule": kd["S Best single-signal rule"].map(f), "EL rule": kd["S Expected-loss rule"].map(f),
        "GBM": kd["S ML policy (GBM)"].map(f),
        "GBM - EL, documents": [f"{d:+.2f} [{l:+.2f}, {h:+.2f}]" for d, l, h in
                                zip(kd["GBM-EL per 1000 (doc)"], kd["lo (doc)"], kd["hi (doc)"])],
        "GBM - EL, vendors": [f"{d:+.2f} [{l:+.2f}, {h:+.2f}]" for d, l, h in
                              zip(kd["GBM-EL per 1000 (vendor)"], kd["lo (vendor)"], kd["hi (vendor)"])]})
    write_table(t1, out / "tables/tab_unnecessary_check.tex",
                "Normalised saving when a check on an item that needs no correction costs an extra k (c = 0.1, "
                "e = 0.5; k relative to the mean correction cost). Differences are cost per 1,000 items with 95% "
                "cluster-bootstrap intervals.", "tab:unnecessary_check", synthetic, "llrrrll")
    p = lambda x: f"{100 * x:.1f}"
    e2 = et[et["policy"] != "positive rate by value quintile"]
    t2 = pd.DataFrame({"Regime": e2["regime"], "Policy": e2["policy"], "Checked (%)": e2["check_rate"].map(p),
                       "Precision (%)": e2["precision"].map(p), "Recall (%)": e2["recall"].map(p),
                       **{f"Q{qi + 1}": e2[f"check_rate_q{qi + 1}"].map(p) for qi in range(5)}})
    write_table(t2, out / "tables/tab_error_types.tex",
                "Checks made by each policy at the base case (c = 0.1, e = 0.5). Precision: share of checked items "
                "that need a correction; recall: share of items needing a correction that are checked; Q1 to Q5: "
                "share of items checked in each order-value quintile of the test fold (Q5 highest).",
                "tab:error_types", synthetic, "llrrrrrrrr")
    return kd, et


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B)
