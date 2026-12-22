"""End-to-end study runner.

usage:  python -m p2p.run <log file> <output dir> [--quick]

Writes results/ (csv + json), figures/ (pdf) and tables/ + macros.tex that the
LaTeX manuscript \\input{}s directly, so the paper always reflects the last run.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import figures as F
from .build import BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, bootstrap_metric_ci, bootstrap_metric_diff, chrono_split, make_model, pred_metrics
from .policies import (bootstrap_unit, cluster_codes_for, cost_ref, fit_risk_map, normalised_saving,
                       p_always, p_bayes, p_capacity, p_governed, p_never, p_oracle, paired_bootstrap,
                       realised_cost, register_test_clusters, rework_cost, tune_threshold)

# Transparent expected-loss rule (rung 2 of the decision-value ladder): intervene iff
# rho_vendor * e * C_i > c, with rho_vendor the maturity-adjusted vendor correction rate.
# EL_RULE maps the rate through an isotonic fit on the calibration fold, the same calibration
# step the ML policies get; EL_RULE_RAW uses the rate as it is. EL_RULE is pre-specified as
# the reference (no selection between the two on any fold).
EL_RULE = "Rule: vendor expected loss"
EL_RULE_RAW = "Rule: vendor expected loss (raw rate)"

BASE_C, BASE_E = 0.10, 0.50
C_GRID = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
E_GRID = [0.25, 0.50, 0.75, 1.00]
KAPPAS = [0.05, 0.10, 0.20]
P_FLOORS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.01]


# ----------------------------------------------------------------- helpers
def fmt(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def tex_escape(s: str) -> str:
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def write_table(df: pd.DataFrame, path: Path, caption: str, label: str, synthetic: bool,
                colspec: str | None = None):
    if synthetic:
        caption = r"\textbf{[SYNTHETIC PIPELINE TEST -- NOT EMPIRICAL RESULTS]} " + caption
    colspec = colspec or ("l" * 1 + "r" * (df.shape[1] - 1))
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(tex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(tex_escape(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


class Ctx:
    def __init__(self, split, fsets, regime):
        self.tr, self.ca, self.te = split["train"], split["calib"], split["test"]
        ref = cost_ref(self.tr, regime)
        self.C = {k: rework_cost(d, regime, ref) for k, d in
                  (("tr", self.tr), ("ca", self.ca), ("te", self.te))}
        self.y = {"tr": self.tr["y"].values, "ca": self.ca["y"].values, "te": self.te["y"].values}
        # single-feature risk for the transparent expected-loss rule
        self.vrate = self.vrisk = None
        if "vendor_hist_rate" in self.ca:
            self.vrate = {"ca": self.ca["vendor_hist_rate"].values, "te": self.te["vendor_hist_rate"].values}
            iso = fit_risk_map(self.vrate["ca"], self.y["ca"])
            self.vrisk = {k: iso.predict(v) for k, v in self.vrate.items()}


# ----------------------------------------------------------------- policy evaluation
def evaluate_policies(ctx: Ctx, preds: dict, c: float, e: float, main_key: str):
    """Return dict name -> (intervene vector on test, per-case cost)."""
    yte, Cte, yca, Cca = ctx.y["te"], ctx.C["te"], ctx.y["ca"], ctx.C["ca"]
    n = len(yte)
    out = {}

    def add(name, act):
        out[name] = (act, realised_cost(act, yte, Cte, c, e))

    add("No intervention", p_never(n))
    add("Intervene on all", p_always(n))
    # tuned business rules (thresholds chosen on the calibration fold)
    t = tune_threshold(ctx.ca["value"].values, yca, Cca, c, e)
    add("Rule: order value", ctx.te["value"].values >= t)
    if "vendor_hist_rate" in ctx.te:
        t = tune_threshold(ctx.ca["vendor_hist_rate"].values, yca, Cca, c, e)
        add("Rule: vendor history", ctx.te["vendor_hist_rate"].values >= t)
    if ctx.vrisk is not None:
        # transparent expected-loss rules: the Bayes inequality with one feature as the risk
        add(EL_RULE, p_bayes(ctx.vrisk["te"], Cte, c, e))
        add(EL_RULE_RAW, p_bayes(ctx.vrate["te"], Cte, c, e))
    for key, pr in preds.items():
        add(f"ML-Bayes {key}", p_bayes(pr["te_cal"], Cte, c, e))
    pm = preds[main_key]
    add(f"ML-Bayes {main_key} (uncalibrated)", p_bayes(pm["te_raw"], Cte, c, e))
    t = tune_threshold(pm["ca_raw"] * Cca, yca, Cca, c, e)
    add(f"ML-tuned {main_key} (uncalibrated)", pm["te_raw"] * Cte >= t)
    add("Oracle (perfect information)", p_oracle(yte, Cte, c, e))
    return out


def best_rule(ctx, c, e):
    """Choose the better business rule on the calibration fold (no test peeking)."""
    yca, Cca = ctx.y["ca"], ctx.C["ca"]
    best = None
    for col, name in (("value", "Rule: order value"), ("vendor_hist_rate", "Rule: vendor history")):
        if col not in ctx.ca:
            continue
        t = tune_threshold(ctx.ca[col].values, yca, Cca, c, e)
        cost = realised_cost(ctx.ca[col].values >= t, yca, Cca, c, e).mean()
        if best is None or cost < best[0]:
            best = (cost, name)
    return best[1]


# ----------------------------------------------------------------- main
def main(log_path: str, out_dir: str, quick: bool = False, horizon: int = 90, outcome: str = "correction",
         cluster: str | None = None, B: int | None = None):
    t_start = time.time()
    out = Path(out_dir)
    for sub in ("results", "figures", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    B = B or (150 if quick else 500)   # base-case replicates; grid cells use B // 2

    ev, q = load_log(log_path)
    synthetic = q["synthetic"]
    from .build import OUTCOMES
    cfg = BuildConfig(horizon_days=horizon, rework=OUTCOMES[outcome])
    q["outcome"] = outcome
    cases = build_cases(ev, cfg)
    q.update(cfg.report)
    split = chrono_split(cases)
    q["split_bounds"] = split["bounds"]
    q["purged_cases"] = split["purged"]
    for k in ("train", "calib", "test"):
        q[f"n_{k}"] = int(len(split[k]))
        q[f"pos_rate_{k}"] = float(split[k]["y"].mean())
    # fold date ranges and test-fold structure
    for k in ("train", "calib", "test"):
        q[f"t0_range_{k}"] = [str(split[k]["t0"].min()), str(split[k]["t0"].max())]
    T = pd.Timestamp(split["bounds"][1])
    q["deployment_time_T"] = str(T)
    q["items_aug_oct_decided_before_T"] = int(((cases["t0"] >= T.normalize()) & (cases["t0"] < T)).sum())
    te_ = split["test"]
    if "purch_doc" in te_ and "vendor" in te_:
        q["test_documents"] = int(te_["purch_doc"].nunique())
        q["test_vendors"] = int(te_["vendor"].nunique())
        q["share_documents_with_several_vendors"] = float((te_.groupby("purch_doc")["vendor"].nunique() > 1).mean())
    q["bootstrap_B_base"], q["bootstrap_B_grid"] = B, B // 2
    print(json.dumps({k: v for k, v in q.items() if k != "activities"}, indent=1, default=str))

    fsets = feature_sets(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    q["bootstrap_clusters"] = register_test_clusters(te, cluster)
    unit = bootstrap_unit()

    # ---------------- RQ1/RQ4: predictive performance ----------------
    preds, rows, fitted = {}, [], {}
    for fs, (num, cat) in fsets.items():
        for kind in ("logreg", "lgbm"):
            key = f"{'LR' if kind == 'logreg' else 'GBM'}-{fs}"
            m = Calibrated(make_model(kind, num, cat), num, cat).fit(tr).calibrate(ca)
            fitted[key] = m
            pr = {"te_raw": m.raw(te), "te_cal": m.proba(te), "ca_raw": m.raw(ca), "ca_cal": m.proba(ca)}
            preds[key] = pr
            for cal in ("raw", "cal"):
                met = pred_metrics(te["y"].values, pr[f"te_{cal}"])
                lo, hi = bootstrap_metric_ci(te["y"].values, pr[f"te_{cal}"],
                                             lambda a, b: pred_metrics(a, b)["pr_auc"], B=min(B, 200))
                rows.append({"model": key, "calibration": "isotonic" if cal == "cal" else "none",
                             **met, "pr_auc_lo": lo, "pr_auc_hi": hi})
            print("fitted", key, rows[-1])
    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(out / "results/predictive.csv", index=False)
    from sklearn.metrics import average_precision_score as _ap
    diffs = []
    for a, b_ in (("GBM-object", "GBM-flat"), ("LR-object", "LR-flat"), ("GBM-object", "LR-object")):
        if a in preds and b_ in preds:
            d = bootstrap_metric_diff(te["y"].values, preds[a]["te_cal"], preds[b_]["te_cal"], _ap, B=min(B, 1000))
            diffs.append({"model_a": a, "model_b": b_, "pr_auc_diff": d["diff"], "lo": d["lo"], "hi": d["hi"], "p": d["p"]})
    pd.DataFrame(diffs).to_csv(out / "results/prauc_diff.csv", index=False)
    # main model chosen on the calibration fold (raw scores), never on the test fold
    from sklearn.metrics import average_precision_score
    cal_ap = {k: average_precision_score(ca["y"].values, v["ca_raw"]) for k, v in preds.items()}
    MAIN = max(cal_ap, key=cal_ap.get)
    FLAT = MAIN.split("-")[0] + "-flat"          # same learner, flat features (RQ4 ablation)
    ALT = ("LR" if MAIN.startswith("GBM") else "GBM") + "-object"
    q["main_model_selection"] = {"selected": MAIN, "calib_pr_auc_raw": cal_ap}

    t2 = pred_df.assign(**{
        "Model": pred_df["model"], "Calibration": pred_df["calibration"],
        "ROC-AUC": pred_df["roc_auc"].map(fmt),
        "PR-AUC [95% CI]": [f"{fmt(a)} [{fmt(l)}, {fmt(h)}]" for a, l, h in
                            zip(pred_df["pr_auc"], pred_df["pr_auc_lo"], pred_df["pr_auc_hi"])],
        "Brier": pred_df["brier"].map(lambda x: fmt(x, 4)), "ECE": pred_df["ece"].map(lambda x: fmt(x, 4)),
    })[["Model", "Calibration", "ROC-AUC", "PR-AUC [95% CI]", "Brier", "ECE"]]
    write_table(t2, out / "tables/tab_predictive.tex",
                "Predictive performance on the chronological test fold. GBM = gradient boosting (LightGBM); "
                "flat = case attributes and control-flow prefix; object = flat plus purchasing-document, vendor "
                f"and creator context. PR-AUC intervals from a bootstrap over {unit}.",
                "tab:predictive", synthetic, "llrrrr")

    # ---------------- base-case policy comparison (both cost regimes) ----------------
    base_rows = []
    for regime in ("uniform", "value"):
        ctx = Ctx(split, fsets, regime)
        pol = evaluate_policies(ctx, preds, BASE_C, BASE_E, MAIN)
        never = pol["No intervention"][1].mean()
        orac = pol["Oracle (perfect information)"][1].mean()
        br = best_rule(ctx, BASE_C, BASE_E)
        has_el = EL_RULE in pol
        for name, (act, cost) in pol.items():
            pb = paired_bootstrap(cost, pol[br][1], B=B) if name != br else None
            pe = paired_bootstrap(cost, pol[EL_RULE][1], B=B) if has_el and name != EL_RULE else None
            base_rows.append({"regime": regime, "policy": name, "cost_per_1000": 1000 * cost.mean(),
                              "intervention_rate": act.mean(),
                              "normalised_saving": normalised_saving(cost.mean(), never, orac),
                              "vs_best_rule": br,
                              "diff_vs_rule_per_1000": None if pb is None else 1000 * pb["diff"],
                              "diff_lo": None if pb is None else 1000 * pb["lo"],
                              "diff_hi": None if pb is None else 1000 * pb["hi"],
                              "p_value": None if pb is None else pb["p"],
                              "diff_vs_el_per_1000": None if pe is None else 1000 * pe["diff"],
                              "diff_el_lo": None if pe is None else 1000 * pe["lo"],
                              "diff_el_hi": None if pe is None else 1000 * pe["hi"],
                              "p_value_el": None if pe is None else pe["p"]})
    base = pd.DataFrame(base_rows)
    base.to_csv(out / "results/policies_base.csv", index=False)

    def ci_cell(d, lo, hi):
        return "reference" if d is None or pd.isna(d) else f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"

    for regime in ("uniform", "value"):
        b = base[base["regime"] == regime]
        t3 = pd.DataFrame({
            "Policy": b["policy"],
            "Cost per 1,000 cases": b["cost_per_1000"].map(lambda x: fmt(x, 1)),
            "Intervention rate": b["intervention_rate"].map(lambda x: f"{100 * x:.1f}%"),
            "Normalised saving": b["normalised_saving"].map(fmt),
            "Difference vs best rule [95% CI]": [
                ci_cell(d, lo, hi) for d, lo, hi in zip(b["diff_vs_rule_per_1000"], b["diff_lo"], b["diff_hi"])],
            "Difference vs expected-loss rule [95% CI]": [
                ci_cell(d, lo, hi) for d, lo, hi in zip(b["diff_vs_el_per_1000"], b["diff_el_lo"], b["diff_el_hi"])],
        })
        write_table(t3, out / f"tables/tab_policies_{regime}.tex",
                    f"Realised cost of intervention policies on the test fold, {regime} rework-cost regime, "
                    f"intervention cost $c={BASE_C}$ and assumed effectiveness $e={BASE_E}$. Normalised saving: share "
                    "of the gap between no intervention and the perfect-information oracle that the policy closes. "
                    f"Differences are against the business rule selected on the calibration fold ({b['vs_best_rule'].iloc[0]}) "
                    "and against the transparent expected-loss rule (intervene if $\\hat\\rho_{vendor} e C_i > c$, with the "
                    "vendor's maturity-adjusted rate mapped to a probability on the calibration fold); "
                    f"negative means cheaper; 95\\% intervals from a paired bootstrap over {unit}.",
                    f"tab:pol_{regime}", synthetic, "lrrrrr")

    # ---------------- RQ2/RQ3: sensitivity grid ----------------
    grid_rows = []
    for regime in ("uniform", "value"):
        ctx = Ctx(split, fsets, regime)
        for c in C_GRID:
            for e in E_GRID:
                pol = evaluate_policies(ctx, preds, c, e, MAIN)
                br = best_rule(ctx, c, e)
                never = pol["No intervention"][1].mean()
                orac = pol["Oracle (perfect information)"][1].mean()
                rule_cost = pol[br][1]
                rec = {"regime": regime, "c": c, "e": e, "best_rule": br,
                       "rule_saving": normalised_saving(rule_cost.mean(), never, orac)}
                for tag, name in (("ml", f"ML-Bayes {MAIN}"), ("alt", f"ML-Bayes {ALT}"),
                                  ("flat", f"ML-Bayes {FLAT}"),
                                  ("uncal", f"ML-Bayes {MAIN} (uncalibrated)"),
                                  ("tuned", f"ML-tuned {MAIN} (uncalibrated)")):
                    cost = pol[name][1]
                    rec[f"{tag}_saving"] = normalised_saving(cost.mean(), never, orac)
                    rec[f"{tag}_rate"] = pol[name][0].mean()
                pb = paired_bootstrap(pol[f"ML-Bayes {MAIN}"][1], rule_cost, B=B // 2)
                rec.update({"ml_vs_rule": 1000 * pb["diff"], "ml_vs_rule_lo": 1000 * pb["lo"],
                            "ml_vs_rule_hi": 1000 * pb["hi"]})
                pb = paired_bootstrap(pol[f"ML-Bayes {ALT}"][1], rule_cost, B=B // 2)
                rec.update({"alt_vs_rule": 1000 * pb["diff"], "alt_vs_rule_lo": 1000 * pb["lo"],
                            "alt_vs_rule_hi": 1000 * pb["hi"]})
                pb = paired_bootstrap(pol[f"ML-Bayes {MAIN}"][1], pol[f"ML-Bayes {FLAT}"][1], B=B // 2)
                rec.update({"obj_vs_flat": 1000 * pb["diff"], "obj_vs_flat_lo": 1000 * pb["lo"],
                            "obj_vs_flat_hi": 1000 * pb["hi"]})
                pb = paired_bootstrap(pol[f"ML-Bayes {MAIN}"][1], pol[f"ML-Bayes {MAIN} (uncalibrated)"][1], B=B // 2)
                rec.update({"cal_vs_uncal": 1000 * pb["diff"], "cal_vs_uncal_lo": 1000 * pb["lo"],
                            "cal_vs_uncal_hi": 1000 * pb["hi"]})
                # theta = c/e: decisions, tuned thresholds and savings depend on (c, e) only
                # through theta; cost differences scale with e
                rec["theta"] = round(c / e, 6)
                rec["ml_vs_rule_per_e"] = rec["ml_vs_rule"] / e
                rec["rule_test_saving_negative"] = bool(rec["rule_saving"] < 0)
                if EL_RULE in pol:
                    el_cost = pol[EL_RULE][1]
                    rec["el_saving"] = normalised_saving(el_cost.mean(), never, orac)
                    rec["el_rate"] = pol[EL_RULE][0].mean()
                    rec["el_raw_saving"] = normalised_saving(pol[EL_RULE_RAW][1].mean(), never, orac)
                    for tag, name in (("ml", f"ML-Bayes {MAIN}"), ("alt", f"ML-Bayes {ALT}")):
                        pb = paired_bootstrap(pol[name][1], el_cost, B=B // 2)
                        rec.update({f"{tag}_vs_el": 1000 * pb["diff"], f"{tag}_vs_el_lo": 1000 * pb["lo"],
                                    f"{tag}_vs_el_hi": 1000 * pb["hi"]})
                    pb = paired_bootstrap(el_cost, rule_cost, B=B // 2)
                    rec.update({"el_vs_rule": 1000 * pb["diff"], "el_vs_rule_lo": 1000 * pb["lo"],
                                "el_vs_rule_hi": 1000 * pb["hi"]})
                # strict check: the reference is whichever of the tuned rule
                # and no intervention is cheaper ON THE TEST FOLD. This favours the reference.
                cons_name = br if rule_cost.mean() <= never else "No intervention"
                pb = paired_bootstrap(pol[f"ML-Bayes {MAIN}"][1], pol[cons_name][1], B=B // 2)
                rec.update({"strict_reference": cons_name, "ml_vs_strict": 1000 * pb["diff"],
                            "ml_vs_strict_lo": 1000 * pb["lo"], "ml_vs_strict_hi": 1000 * pb["hi"]})
                grid_rows.append(rec)
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(out / "results/sensitivity_grid.csv", index=False)

    # one row per distinct theta (cells with equal c/e repeat the same comparison)
    th = (grid.groupby(["regime", "theta"])
          .agg(cells=("c", "size"), rule_saving=("rule_saving", "mean"), ml_saving=("ml_saving", "mean"),
               **({"el_saving": ("el_saving", "mean")} if "el_saving" in grid else {}),
               ml_rate=("ml_rate", "mean"), ml_vs_rule_per_e=("ml_vs_rule_per_e", "mean"),
               saving_spread=("ml_saving", lambda s: s.max() - s.min()))
          .reset_index())
    th.to_csv(out / "results/sensitivity_by_theta.csv", index=False)
    q["grid_distinct_theta"] = {r: int((th["regime"] == r).sum()) for r in ("uniform", "value")}
    # identical savings within a theta confirm the reduction; report the largest deviation
    q["grid_theta_max_saving_spread"] = float(th["saving_spread"].max())

    def verdict(lo, hi):
        return "better" if hi < 0 else ("worse" if lo > 0 else "n.s.")

    summ = []
    for regime in ("uniform", "value"):
        g = grid[grid["regime"] == regime]
        for comp, lab in (("ml_vs_rule", f"{MAIN} (Bayes) vs best tuned rule"),
                          ("alt_vs_rule", f"{ALT} (Bayes) vs best tuned rule"),
                          ("ml_vs_el", f"{MAIN} (Bayes) vs expected-loss rule"),
                          ("alt_vs_el", f"{ALT} (Bayes) vs expected-loss rule"),
                          ("el_vs_rule", "Expected-loss rule vs best tuned rule"),
                          ("ml_vs_strict", f"{MAIN} (Bayes) vs better of rule and no intervention (test fold)"),
                          ("obj_vs_flat", f"Object context vs flat features ({MAIN.split('-')[0]}, Bayes)"),
                          ("cal_vs_uncal", f"Isotonic-calibrated vs uncalibrated ({MAIN}, Bayes)")):
            if f"{comp}_lo" not in g:
                continue
            v = [verdict(lo, hi) for lo, hi in zip(g[f"{comp}_lo"], g[f"{comp}_hi"])]
            summ.append({"Cost regime": regime, "Comparison": lab, "Cells": len(v),
                         "Significantly cheaper": sum(x == "better" for x in v),
                         "No significant difference": sum(x == "n.s." for x in v),
                         "Significantly costlier": sum(x == "worse" for x in v)})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "results/sensitivity_summary.csv", index=False)
    write_table(summ.astype(str), out / "tables/tab_sensitivity.tex",
                f"Robustness of policy comparisons across the {len(C_GRID)}$\\times${len(E_GRID)} grid of "
                "intervention cost $c$ and assumed effectiveness $e$. A cell counts as significant when the 95\\% "
                f"interval of the cost difference (paired bootstrap over {unit}) excludes zero.",
                "tab:sensitivity", synthetic, "llrrrr")
    F.sensitivity_heatmaps(grid, out / "figures/fig_sensitivity.pdf", synthetic)

    # ---------------- capacity-constrained policies ----------------
    cap_rows = []
    week = te["t0"].dt.to_period("W").astype(str).values
    for regime in ("uniform", "value"):
        ctx = Ctx(split, fsets, regime)
        for kappa in KAPPAS:
            scores = {f"ML expected loss ({MAIN})": preds[MAIN]["te_cal"] * ctx.C["te"],
                      "Order value": te["value"].values,
                      "Vendor history rate": te["vendor_hist_rate"].values if "vendor_hist_rate" in te else None,
                      "Vendor expected loss (rate x cost)": (ctx.vrisk["te"] * ctx.C["te"]
                                                             if ctx.vrisk is not None else None)}
            never = realised_cost(p_never(len(te)), ctx.y["te"], ctx.C["te"], BASE_C, BASE_E)
            ref = None
            for name, s in scores.items():
                if s is None:
                    continue
                act = p_capacity(s, week, kappa)
                cost = realised_cost(act, ctx.y["te"], ctx.C["te"], BASE_C, BASE_E)
                prevented = (never - cost).sum() + act.sum() * BASE_C  # rework cost prevented
                rec = {"regime": regime, "kappa": kappa, "ranking": name,
                       "cost_per_1000": 1000 * cost.mean(),
                       "precision": float(ctx.y["te"][act].mean()) if act.any() else float("nan"),
                       "rework_cost_prevented_share": float(prevented / (ctx.y["te"] * ctx.C["te"]).sum())}
                if ref is None:
                    ref = cost
                else:
                    pb = paired_bootstrap(ref, cost, B=B // 2)
                    rec.update({"ml_minus_this": 1000 * pb["diff"], "lo": 1000 * pb["lo"], "hi": 1000 * pb["hi"]})
                cap_rows.append(rec)
    cap = pd.DataFrame(cap_rows)
    cap.to_csv(out / "results/capacity.csv", index=False)
    t6 = pd.DataFrame({
        "Regime": cap["regime"], "Weekly capacity": cap["kappa"].map(lambda k: f"{int(100 * k)}%"),
        "Ranking": cap["ranking"], "Cost per 1,000": cap["cost_per_1000"].map(lambda x: fmt(x, 1)),
        "Precision": cap["precision"].map(fmt),
        "Rework cost prevented": cap["rework_cost_prevented_share"].map(lambda x: f"{100 * x:.1f}%"),
        "ML minus this ranking [95% CI]": ["reference" if pd.isna(d) else f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                                           for d, lo, hi in zip(cap.get("ml_minus_this", np.nan),
                                                                cap.get("lo", np.nan), cap.get("hi", np.nan))]})
    write_table(t6, out / "tables/tab_capacity.tex",
                f"Capacity-constrained intervention ($c={BASE_C}$, $e={BASE_E}$): each week, only the top share "
                f"of new purchase-order items can be pre-checked. Negative differences favour the ML ranking; 95\\% intervals "
                f"from a paired bootstrap over {unit}.",
                "tab:capacity", synthetic, "lllrrrr")

    # ---------------- RQ5: temporal drift (rolling origin) ----------------
    drift_parts, rule_parts = [], []
    for key in (MAIN, ALT):
        d, r = drift_study(cases, fsets, key, quick, B=min(B, 300))
        q[f"drift_origin_{key}"] = dict(d.attrs)
        drift_parts.append(d.assign(model=key))
        rule_parts.append(r.assign(model=key))
    drift = pd.concat(drift_parts, ignore_index=True)
    drift.to_csv(out / "results/drift.csv", index=False)
    drift_rules = pd.concat(rule_parts, ignore_index=True)
    drift_rules.to_csv(out / "results/drift_rules.csv", index=False)
    dr = drift_rules[drift_rules["model"] == MAIN].copy()
    for col in ("el_saving", "ml_vs_el", "ml_vs_el_lo", "ml_vs_el_hi"):
        if col not in dr:
            dr[col] = np.nan

    def ci(d, lo, hi):
        return "--" if pd.isna(d) else f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"

    write_table(pd.DataFrame({
        "Regime": dr["regime"], "Test month": dr["month"], "Items": dr["n"].map(lambda x: f"{x:,}"),
        "Best rule": dr["best_rule"].str.replace("Rule: ", ""),
        "Saving rule": dr["rule_saving"].map(fmt), "Saving EL rule": dr["el_saving"].map(fmt),
        f"Saving {MAIN}": dr["ml_saving"].map(fmt),
        "ML minus best rule [95% CI]": [ci(*v) for v in zip(dr["ml_vs_rule"], dr["ml_vs_rule_lo"], dr["ml_vs_rule_hi"])],
        "ML minus EL rule [95% CI]": [ci(*v) for v in zip(dr["ml_vs_el"], dr["ml_vs_el_lo"], dr["ml_vs_el_hi"])]}),
        out / "tables/tab_drift_rules.tex",
        f"Rolling-origin comparison of the static {MAIN} Bayes policy with the best tuned rule and the transparent "
        f"expected-loss (EL) rule per monthly test window ($c={BASE_C}$, $e={BASE_E}$). Model, calibration map and rule "
        "thresholds use only labels known at the first origin. Differences in cost per 1,000 items; 95\\% intervals from a "
        f"paired bootstrap over {unit} within each window. The requisition-logging break starts in September 2018.",
        "tab:drift_rules", synthetic, "llrlrrrrr")
    F.drift_plot(drift[drift["model"] == MAIN], out / "figures/fig_drift.pdf", synthetic)
    dsum = drift.groupby(["model", "strategy"])[["pr_auc", "ece", "saving"]].mean().reset_index()
    write_table(pd.DataFrame({"Model": dsum["model"], "Strategy": dsum["strategy"], "Mean PR-AUC": dsum["pr_auc"].map(fmt),
                              "Mean ECE": dsum["ece"].map(lambda x: fmt(x, 4)),
                              "Mean normalised saving": dsum["saving"].map(fmt)}),
                out / "tables/tab_drift.tex",
                f"Rolling-origin evaluation over {drift['month'].nunique()} monthly test windows "
                f"(uniform regime, $c={BASE_C}$, $e={BASE_E}$). Static: fitted once; recalibrated: isotonic map "
                "refitted monthly on the most recently labelled cases; retrained: model and map refitted monthly.",
                "tab:drift", synthetic, "llrrr")

    # ---------------- RQ6: governance frontier (both regimes) ----------------
    gov_rows = []
    v_cut = np.quantile(ca["value"].values, 0.90)
    hv = te["value"].values >= v_cut
    p = preds[MAIN]["te_cal"]
    yte = te["y"].values
    C_val = Ctx(split, fsets, "value").C["te"]           # exposure always valued by order value
    hv_loss_total = (yte * C_val * hv).sum()
    for regime in ("uniform", "value"):
        ctx = Ctx(split, fsets, regime)
        Cte = ctx.C["te"]
        for pf in P_FLOORS:
            act = p_governed(p, Cte, BASE_C, BASE_E, te["value"].values, v_cut, pf)
            cost = realised_cost(act, yte, Cte, BASE_C, BASE_E)
            gov_rows.append({"regime": regime, "policy": "Bayes only" if pf > 1 else "Bayes + mandatory review",
                             "p_floor": pf, "cost_per_1000": 1000 * cost.mean(), "review_rate": act.mean(),
                             "unreviewed_highvalue_exposure": (yte * C_val * hv * (~act)).sum() / hv_loss_total})
        t = tune_threshold(ca["value"].values, ctx.y["ca"], ctx.C["ca"], BASE_C, BASE_E)
        act = te["value"].values >= t
        cost = realised_cost(act, yte, Cte, BASE_C, BASE_E)
        gov_rows.append({"regime": regime, "policy": "Rule: order value", "p_floor": np.nan,
                         "cost_per_1000": 1000 * cost.mean(), "review_rate": act.mean(),
                         "unreviewed_highvalue_exposure": (yte * C_val * hv * (~act)).sum() / hv_loss_total})
    gov = pd.DataFrame(gov_rows)
    gov.to_csv(out / "results/governance.csv", index=False)
    F.governance_plot(gov, out / "figures/fig_governance.pdf", synthetic)
    write_table(pd.DataFrame({
        "Regime": gov["regime"], "Policy": gov["policy"],
        "Risk floor for high-value review": gov["p_floor"].map(
            lambda x: "--" if pd.isna(x) else ("none" if x > 1 else fmt(x, 2))),
        "Cost per 1,000": gov["cost_per_1000"].map(lambda x: fmt(x, 1)),
        "Review rate": gov["review_rate"].map(lambda x: f"{100 * x:.1f}%"),
        "Unreviewed high-value rework exposure": gov["unreviewed_highvalue_exposure"].map(lambda x: f"{100 * x:.1f}%")}),
        out / "tables/tab_governance.tex",
        f"Governance trade-off ($c={BASE_C}$, $e={BASE_E}$, {MAIN}). High-value items (top decile of order value on the "
        "calibration fold) are routed to mandatory human review when their calibrated risk reaches the floor. "
        "Exposure is the share of value-weighted rework cost among high-value test items that falls on items "
        "executed without review.",
        "tab:governance", synthetic, "lllrrr")

    # ---------------- governance across the cost grid ----------------
    gg_rows = []
    for regime in ("uniform", "value"):
        ctx = Ctx(split, fsets, regime)
        Cte = ctx.C["te"]
        for c in C_GRID:
            for e in E_GRID:
                rec = {"regime": regime, "c": c, "e": e}
                for tag, pf in (("bayes", 1.01), ("floor10", 0.10), ("full", 0.0)):
                    act = p_governed(p, Cte, c, e, te["value"].values, v_cut, pf)
                    rec[f"{tag}_cost"] = 1000 * realised_cost(act, yte, Cte, c, e).mean()
                    rec[f"{tag}_exposure"] = (yte * C_val * hv * (~act)).sum() / hv_loss_total
                rec["full_extra_pct"] = 100 * (rec["full_cost"] / rec["bayes_cost"] - 1)
                rec["floor10_extra_pct"] = 100 * (rec["floor10_cost"] / rec["bayes_cost"] - 1)
                gg_rows.append(rec)
    gg = pd.DataFrame(gg_rows)
    gg.to_csv(out / "results/governance_grid.csv", index=False)
    gsum = []
    for regime in ("uniform", "value"):
        g = gg[gg["regime"] == regime]
        def rng(col, d=1, pct=False):
            def f(x):
                t = f"{(100 * x if pct else x):.{d}f}"
                return ("0." + "0" * d if t == "-0." + "0" * d else t) + "%"
            return f"{f(g[col].median())} ({f(g[col].min())}--{f(g[col].max())})"
        gsum.append({"Regime": regime,
                     "Exposure, Bayes only": rng("bayes_exposure", pct=True),
                     "Extra cost, floor 0.10": rng("floor10_extra_pct"),
                     "Exposure, floor 0.10": rng("floor10_exposure", pct=True),
                     "Extra cost, full review": rng("full_extra_pct")})
    write_table(pd.DataFrame(gsum), out / "tables/tab_governance_grid.tex",
                f"Governance across the {len(C_GRID)}$\\times${len(E_GRID)} cost grid ({MAIN}): median (minimum--maximum) "
                "over the 24 scenarios. Exposure is the share of value-weighted rework cost among high-value test items "
                "that falls on unreviewed items. Extra cost is relative to the Bayes policy without mandatory review; "
                "full review routes every high-value item to review.",
                "tab:governance_grid", synthetic, "lrrrr")

    # ---------------- sensitivity to the shape of value-weighted costs ----------------
    cs_rows, cs_cells = [], []
    for regime in ("value_log", "value", "value_linear"):
        ctx = Ctx(split, fsets, regime)
        rec = {"regime": regime}
        pol = evaluate_policies(ctx, preds, BASE_C, BASE_E, MAIN)
        never = pol["No intervention"][1].mean()
        orac = pol["Oracle (perfect information)"][1].mean()
        br = best_rule(ctx, BASE_C, BASE_E)
        pb = paired_bootstrap(pol[f"ML-Bayes {MAIN}"][1], pol[br][1], B=B)
        rec.update({"best_rule": br, "rule_saving": normalised_saving(pol[br][1].mean(), never, orac),
                    "ml_saving": normalised_saving(pol[f"ML-Bayes {MAIN}"][1].mean(), never, orac),
                    "alt_saving": normalised_saving(pol[f"ML-Bayes {ALT}"][1].mean(), never, orac),
                    "diff": 1000 * pb["diff"], "lo": 1000 * pb["lo"], "hi": 1000 * pb["hi"],
                    "rule_cost": 1000 * pol[br][1].mean()})
        if EL_RULE in pol:
            pe = paired_bootstrap(pol[f"ML-Bayes {MAIN}"][1], pol[EL_RULE][1], B=B)
            rec.update({"el_saving": normalised_saving(pol[EL_RULE][1].mean(), never, orac),
                        "diff_el": 1000 * pe["diff"], "lo_el": 1000 * pe["lo"], "hi_el": 1000 * pe["hi"]})
        better = worse = better_el = worse_el = 0
        for c in C_GRID:
            for e in E_GRID:
                pol = evaluate_policies(ctx, preds, c, e, MAIN)
                nv_, oc_ = pol["No intervention"][1].mean(), pol["Oracle (perfect information)"][1].mean()
                brc = best_rule(ctx, c, e)
                b = paired_bootstrap(pol[f"ML-Bayes {MAIN}"][1], pol[brc][1], B=B // 2)
                better += b["hi"] < 0
                worse += b["lo"] > 0
                cell = {"regime": regime, "c": c, "e": e, "theta": round(c / e, 6), "best_rule": brc,
                        "rule_saving": normalised_saving(pol[brc][1].mean(), nv_, oc_),
                        "ml_saving": normalised_saving(pol[f"ML-Bayes {MAIN}"][1].mean(), nv_, oc_),
                        "ml_vs_rule": 1000 * b["diff"], "ml_vs_rule_lo": 1000 * b["lo"], "ml_vs_rule_hi": 1000 * b["hi"]}
                if EL_RULE in pol:
                    b = paired_bootstrap(pol[f"ML-Bayes {MAIN}"][1], pol[EL_RULE][1], B=B // 2)
                    better_el += b["hi"] < 0
                    worse_el += b["lo"] > 0
                    cell.update({"el_saving": normalised_saving(pol[EL_RULE][1].mean(), nv_, oc_),
                                 "ml_vs_el": 1000 * b["diff"], "ml_vs_el_lo": 1000 * b["lo"], "ml_vs_el_hi": 1000 * b["hi"]})
                cs_cells.append(cell)
        rec.update({"grid_better": better, "grid_worse": worse, "grid_cells": len(C_GRID) * len(E_GRID),
                    "grid_better_el": better_el, "grid_worse_el": worse_el})
        cs_rows.append(rec)
        print("cost shape", rec, flush=True)
    cs = pd.DataFrame(cs_rows)
    cs.to_csv(out / "results/costshape.csv", index=False)
    pd.DataFrame(cs_cells).to_csv(out / "results/costshape_grid.csv", index=False)
    lab = {"value_log": "$1+\\log(1+v)$", "value": "$\\sqrt{1+v}$ (main)", "value_linear": "$1+v$"}
    write_table(pd.DataFrame({
        "Cost shape": cs["regime"].map(lab),
        "Best rule": cs["best_rule"].str.replace("Rule: ", ""),
        "Saving rule": cs["rule_saving"].map(fmt), f"Saving {MAIN}": cs["ml_saving"].map(fmt),
        f"Saving {ALT}": cs["alt_saving"].map(fmt),
        "Diff. [95% CI]": [f"{d:+.1f} [{l:+.1f}, {h:+.1f}]" for d, l, h in zip(cs["diff"], cs["lo"], cs["hi"])],
        "Grid cells cheaper / costlier": [f"{a} / {b}" for a, b in zip(cs["grid_better"], cs["grid_worse"])],
        **({"Saving EL rule": cs["el_saving"].map(fmt),
            "Diff. vs EL rule [95% CI]": [f"{d:+.1f} [{l:+.1f}, {h:+.1f}]"
                                          for d, l, h in zip(cs["diff_el"], cs["lo_el"], cs["hi_el"])],
            "Grid cells cheaper / costlier vs EL rule": [f"{a} / {b}" for a, b in
                                                         zip(cs["grid_better_el"], cs["grid_worse_el"])]}
           if "el_saving" in cs else {})}),
        out / "tables/tab_costshape.tex",
        f"Sensitivity to the shape of value-weighted rework costs $C_i$, with $v$ the net order value (base case $c={BASE_C}$, "
        f"$e={BASE_E}$). Saving = normalised saving; Diff. = {MAIN} Bayes policy minus best tuned rule in cost per 1,000 "
        f"items (paired bootstrap over {unit}); grid counts are scenarios of the 24-cell grid in which {MAIN} is "
        "significantly cheaper or costlier than the best rule. EL rule = transparent expected-loss rule "
        "(vendor rate $\\times$ rework cost).",
        "tab:costshape", synthetic, "llrrrrr" + ("rrr" if "el_saving" in cs else ""))

    # ---------------- reliability figure ----------------
    F.reliability(te["y"].values, preds[MAIN]["te_raw"], preds[MAIN]["te_cal"],
                  out / "figures/fig_reliability.pdf", synthetic)

    # ---------------- macros for the manuscript ----------------
    bu = base[base["regime"] == "uniform"].set_index("policy")
    g_u = grid[grid["regime"] == "uniform"]
    macros = {
        "DataStatus": "SYNTHETIC PIPELINE TEST" if synthetic else "BPIC 2019",
        "NEvents": f"{q['raw_events']:,}", "NCasesFinal": f"{q['cases_final']:,}",
        "NTrain": f"{q['n_train']:,}", "NCalib": f"{q['n_calib']:,}", "NTest": f"{q['n_test']:,}",
        "NPurged": f"{q['purged_cases']:,}", "NCensored": f"{q['cases_censored_dropped']:,}",
        "NOutWindow": f"{q['cases_outside_window_dropped']:,}",
        "PosRate": f"{100 * q['positive_rate']:.1f}", "PosRateTest": f"{100 * q['pos_rate_test']:.1f}",
        "Horizon": str(horizon),
        "MainPRAUC": fmt(pred_df.query("model==@MAIN and calibration=='isotonic'")["pr_auc"].iloc[0]),
        "MainModel": MAIN,
        "FlatPRAUC": fmt(pred_df.query("model==@FLAT and calibration=='isotonic'")["pr_auc"].iloc[0]),
        "MainSavingBase": fmt(bu.loc[f"ML-Bayes {MAIN}", "normalised_saving"]),
        "RuleSavingBase": fmt(bu.loc[bu["vs_best_rule"].iloc[0], "normalised_saving"]),
        "GridCells": str(len(g_u)),
        "GridMLBetter": str(int((g_u["ml_vs_rule_hi"] < 0).sum())),
        "GridMLWorse": str(int((g_u["ml_vs_rule_lo"] > 0).sum())),
        "GridAltBetter": str(int((g_u["alt_vs_rule_hi"] < 0).sum())),
        "GridAltWorse": str(int((g_u["alt_vs_rule_lo"] > 0).sum())),
        "AltModel": ALT,
        "GridObjBetter": str(int((g_u["obj_vs_flat_hi"] < 0).sum())),
        "GridCalBetter": str(int((g_u["cal_vs_uncal_hi"] < 0).sum())),
    }
    if "ml_vs_el_hi" in grid:
        bv = base[base["regime"] == "value"].set_index("policy")
        g_v = grid[grid["regime"] == "value"]
        macros.update({
            "ELSavingUniform": fmt(bu.loc[EL_RULE, "normalised_saving"]),
            "ELSavingValue": fmt(bv.loc[EL_RULE, "normalised_saving"]),
            "GridMLvsELBetterUniform": str(int((g_u["ml_vs_el_hi"] < 0).sum())),
            "GridMLvsELWorseUniform": str(int((g_u["ml_vs_el_lo"] > 0).sum())),
            "GridMLvsELBetterValue": str(int((g_v["ml_vs_el_hi"] < 0).sum())),
            "GridMLvsELWorseValue": str(int((g_v["ml_vs_el_lo"] > 0).sum())),
            "GridThetaUniform": str(q["grid_distinct_theta"]["uniform"]),
        })
    (out / "tables/macros.tex").write_text(
        "\n".join(rf"\newcommand{{\{k}}}{{{tex_escape(v)}}}" for k, v in macros.items()) + "\n")

    q["runtime_sec"] = round(time.time() - t_start, 1)
    q["config"] = {"horizon_days": horizon, "base_c": BASE_C, "base_e": BASE_E, "c_grid": C_GRID,
                   "e_grid": E_GRID, "bootstrap_B": B, "main_model": MAIN}
    (out / "results/manifest.json").write_text(json.dumps(q, indent=1, default=str))
    print("done in", q["runtime_sec"], "s")


def drift_study(cases, fsets, main_key, quick, B=200):
    """Rolling-origin evaluation (monthly windows) of a static, a recalibrated and a retrained model.

    Timing: the static model is fitted and calibrated only on
    labels known at the FIRST evaluation origin. Earlier versions reused the main split, whose
    labels are known only at T (1 August 2018), while evaluation started in July.

    Returns (drift, rules): drift = uniform-regime metrics per window and strategy, as before;
    rules = per window and cost regime, the static ML policy against the best tuned rule and the
    transparent expected-loss rule, all tuned on folds known at the first origin.
    """
    kind = "logreg" if main_key.startswith("LR") else "lgbm"
    num, cat = fsets[main_key.split("-")[1]]
    c = cases.sort_values("t0")
    months = c["t0"].dt.to_period("M")
    # first origin: the first month by whose start at least 25% of cases are labelled
    start = None
    for m in sorted(months.unique()):
        if (c["r"] <= m.start_time).mean() >= 0.25:
            start = m
            break
    if start is None:
        return pd.DataFrame(), pd.DataFrame()
    origin = chrono_split(cases, deploy_at=start.start_time)
    tr, ca = origin["train"], origin["calib"]
    static = Calibrated(make_model(kind, num, cat), num, cat).fit(tr).calibrate(ca)
    rows, rule_rows = [], []
    for m in sorted(months.unique()):
        if m < start:
            continue
        s = m.start_time
        test = c[months == m]
        if test["y"].nunique() < 2 or len(test) < 200:
            continue
        labelled = c[c["r"] <= s]
        recent = labelled[labelled["t0"] >= labelled["t0"].max() - pd.Timedelta(days=30)]
        older = labelled[labelled["t0"] < labelled["t0"].max() - pd.Timedelta(days=30)]
        if recent["y"].nunique() < 2 or older["y"].nunique() < 2:
            continue
        recal = Calibrated(static.model, num, cat)
        recal.calibrate(recent)
        strategies = {"static": static, "recalibrated": recal}
        if not quick or len(rows) % 2 == 0:
            strategies["retrained"] = Calibrated(make_model(kind, num, cat), num, cat).fit(older).calibrate(recent)
        y = test["y"].values
        C = np.ones(len(test))
        never = realised_cost(p_never(len(y)), y, C, BASE_C, BASE_E).mean()
        orac = realised_cost(p_oracle(y, C, BASE_C, BASE_E), y, C, BASE_C, BASE_E).mean()
        for name, mdl in strategies.items():
            p = mdl.proba(test)
            met = pred_metrics(y, p)
            cost = realised_cost(p_bayes(p, C, BASE_C, BASE_E), y, C, BASE_C, BASE_E).mean()
            rows.append({"month": str(m), "strategy": name, "n": len(test), "pos_rate": y.mean(),
                         **met, "saving": normalised_saving(cost, never, orac)})
        # ML (static) against the rules, both cost regimes
        groups = cluster_codes_for(test)
        pr = {main_key: {"te_cal": static.proba(test), "te_raw": static.raw(test),
                         "ca_raw": static.raw(ca), "ca_cal": static.proba(ca)}}
        for regime in ("uniform", "value"):
            ctx = Ctx({"train": tr, "calib": ca, "test": test}, fsets, regime)
            pol = evaluate_policies(ctx, pr, BASE_C, BASE_E, main_key)
            br = best_rule(ctx, BASE_C, BASE_E)
            nv = pol["No intervention"][1].mean()
            oc = pol["Oracle (perfect information)"][1].mean()
            ml = pol[f"ML-Bayes {main_key}"][1]
            rec = {"month": str(m), "period": "before September" if m < pd.Period("2018-09", "M")
                   else "from September", "regime": regime, "n": len(test), "best_rule": br,
                   "ml_saving": normalised_saving(ml.mean(), nv, oc),
                   "rule_saving": normalised_saving(pol[br][1].mean(), nv, oc)}
            pb = paired_bootstrap(ml, pol[br][1], B=B, groups=groups)
            rec.update({"ml_vs_rule": 1000 * pb["diff"], "ml_vs_rule_lo": 1000 * pb["lo"],
                        "ml_vs_rule_hi": 1000 * pb["hi"]})
            if EL_RULE in pol:
                pb = paired_bootstrap(ml, pol[EL_RULE][1], B=B, groups=groups)
                rec.update({"el_saving": normalised_saving(pol[EL_RULE][1].mean(), nv, oc),
                            "ml_vs_el": 1000 * pb["diff"], "ml_vs_el_lo": 1000 * pb["lo"],
                            "ml_vs_el_hi": 1000 * pb["hi"]})
            rule_rows.append(rec)
    meta = {"first_origin": str(start.start_time), "static_fit_labels_known_by": str(start.start_time),
            "static_n_train": int(len(tr)), "static_n_calib": int(len(ca))}
    drift, rules = pd.DataFrame(rows), pd.DataFrame(rule_rows)
    drift.attrs.update(meta)
    return drift, rules


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--horizon", type=int, default=90)
    ap.add_argument("--outcome", default="correction", choices=["correction", "price_qty", "broad"])
    ap.add_argument("--cluster", default=None, choices=["doc", "vendor", "none"],
                    help="bootstrap resampling unit (default: env P2P_CLUSTER or 'doc')")
    ap.add_argument("--B", type=int, default=None, help="bootstrap replicates for the base case (grid: B // 2)")
    a = ap.parse_args()
    main(a.log, a.out, a.quick, a.horizon, a.outcome, a.cluster, a.B)
