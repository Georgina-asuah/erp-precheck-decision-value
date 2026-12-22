"""Does the step structure of the isotonic map explain the main learner's losses at low break-even risks?

The main analysis calibrates GBM-object with isotonic regression (fixed in advance). Isotonic regression
merges scores into ties, so at low break-even risks large groups of items cross the threshold together.
This module keeps the trained model fixed and changes only the calibration map, each fitted on the
calibration fold:

  isotonic          the main analysis (step function)
  uncalibrated      the model's own probabilities (no map)
  Platt             logistic regression on the logit of the raw score (smooth, two parameters)
  smoothed isotonic linear interpolation between the centres of the isotonic blocks: calibrated like
                    isotonic but strictly increasing, so it creates no ties inside its range

For every cell of the cost grid and both cost regimes it reports the normalised saving and the check
rate of each variant, and paired cost differences (per 1,000 items) against the isotonic variant, the
best single-signal rule and the expected-loss rule, resampling purchasing documents and vendors.
It also reports, at the base case, the expected-loss rule on the vendor's raw rate against GBM-object.

usage: python -m p2p.calibration_variants <log> <out dir> [--horizon 90] [--B 2000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from .build import OUTCOMES, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, chrono_split, ece, make_model
from .policies import (normalised_saving, p_bayes, p_never, p_oracle, paired_bootstrap, realised_cost,
                       register_test_clusters, tune_threshold)
from .run import BASE_C, BASE_E, C_GRID, E_GRID, Ctx, best_rule

VARIANTS = ("isotonic", "uncalibrated", "Platt", "smoothed isotonic")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class PlattMap:
    def fit(self, s, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(s).reshape(-1, 1), y)
        return self

    def predict(self, s):
        return self.lr.predict_proba(_logit(s).reshape(-1, 1))[:, 1]


class SmoothedIsotonic:
    """Interpolate between the centres of the isotonic blocks (strictly increasing inside the range)."""

    def fit(self, s, y, iso):
        v = iso.predict(s)
        d = pd.DataFrame({"s": s, "v": v}).groupby("v")["s"].agg(["min", "max"]).reset_index()
        d["mid"] = (d["min"] + d["max"]) / 2
        d = d.sort_values("mid")
        self.x, self.v = d["mid"].values, d["v"].values
        return self

    def predict(self, s):
        return np.interp(s, self.x, self.v)          # constant beyond the first and last block centre


def main(log, out_dir, horizon=90, B=2000, ev=None, q=None):
    out = Path(out_dir)
    (out / "results").mkdir(parents=True, exist_ok=True)
    if ev is None:
        ev, q = load_log(log)
    cases = build_cases(ev, BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"]))
    split = chrono_split(cases)
    fsets = feature_sets(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    num, cat = fsets["object"]
    m = Calibrated(make_model("lgbm", num, cat), num, cat).fit(tr).calibrate(ca)
    s_ca, s_te = m.raw(ca), m.raw(te)
    y_ca, y_te = ca["y"].values, te["y"].values
    platt = PlattMap().fit(s_ca, y_ca)
    smooth = SmoothedIsotonic().fit(s_ca, y_ca, m.iso)
    p = {"isotonic": m.iso.predict(s_te), "uncalibrated": s_te,
         "Platt": platt.predict(s_te), "smoothed isotonic": smooth.predict(s_te)}

    # predictive properties on the test fold
    pred = []
    for v in VARIANTS:
        vals, counts = np.unique(np.round(p[v], 12), return_counts=True)
        pred.append({"variant": v, "pr_auc": average_precision_score(y_te, p[v]), "brier": brier_score_loss(y_te, p[v]),
                     "ece": ece(y_te, p[v]), "distinct_values": int(len(vals)),
                     "largest_tie_share": float(counts.max() / len(y_te))})
    pred = pd.DataFrame(pred)
    pred.to_csv(out / "results/calibration_variants_predictive.csv", index=False)
    print(pred.to_string(index=False))

    rows, base = [], {}
    for regime in ("uniform", "value"):
        ctx = Ctx(split, fsets, regime)
        Cte = ctx.C["te"]
        for c in C_GRID:
            for e in E_GRID:
                cost = {v: realised_cost(p_bayes(p[v], Cte, c, e), y_te, Cte, c, e) for v in VARIANTS}
                act = {v: p_bayes(p[v], Cte, c, e) for v in VARIANTS}
                never = realised_cost(p_never(len(y_te)), y_te, Cte, c, e).mean()
                orac = realised_cost(p_oracle(y_te, Cte, c, e), y_te, Cte, c, e).mean()
                br = best_rule(ctx, c, e)
                col = "value" if br == "Rule: order value" else "vendor_hist_rate"
                t = tune_threshold(ctx.ca[col].values, ctx.y["ca"], ctx.C["ca"], c, e)
                rule_cost = realised_cost(ctx.te[col].values >= t, y_te, Cte, c, e)
                el_cost = realised_cost(p_bayes(ctx.vrisk["te"], Cte, c, e), y_te, Cte, c, e)
                el_raw_cost = realised_cost(p_bayes(ctx.vrate["te"], Cte, c, e), y_te, Cte, c, e)
                rec = {"regime": regime, "c": c, "e": e, "theta": round(c / e, 6), "best_rule": br,
                       "rule_saving": normalised_saving(rule_cost.mean(), never, orac),
                       "el_saving": normalised_saving(el_cost.mean(), never, orac),
                       "el_raw_saving": normalised_saving(el_raw_cost.mean(), never, orac)}
                for v in VARIANTS:
                    rec[f"{v} saving"] = normalised_saving(cost[v].mean(), never, orac)
                    rec[f"{v} rate"] = float(act[v].mean())
                for unit in ("doc", "vendor"):
                    register_test_clusters(te, unit)
                    for v in VARIANTS:
                        refs = (("rule", rule_cost), ("el", el_cost)) + ((("iso", cost["isotonic"]),)
                                                                          if v != "isotonic" else ())
                        for tag, ref in refs:
                            pb = paired_bootstrap(cost[v], ref, B=B // 2)
                            rec[f"{v} vs {tag} ({unit})"] = 1000 * pb["diff"]
                            rec[f"{v} vs {tag} lo ({unit})"] = 1000 * pb["lo"]
                            rec[f"{v} vs {tag} hi ({unit})"] = 1000 * pb["hi"]
                    if c == BASE_C and e == BASE_E:
                        pb = paired_bootstrap(el_raw_cost, cost["isotonic"], B=B)
                        base[f"{regime} raw EL minus GBM ({unit})"] = [1000 * pb["diff"], 1000 * pb["lo"],
                                                                       1000 * pb["hi"]]
                        pb = paired_bootstrap(el_raw_cost, el_cost, B=B)
                        base[f"{regime} raw EL minus calibrated EL ({unit})"] = [1000 * pb["diff"],
                                                                                 1000 * pb["lo"], 1000 * pb["hi"]]
                rows.append(rec)
                print(regime, c, e, {v: round(rec[f"{v} saving"], 3) for v in VARIANTS})
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "results/calibration_variants_grid.csv", index=False)
    (out / "results/raw_rate_rule_base_case.json").write_text(json.dumps(base, indent=1))
    print(json.dumps(base, indent=1))
    write_tables(grid, pred, out)
    return grid, pred, base


def _num(x, d=3):
    return f"{x:.{d}f}"


def _sgn(x, d=2):
    return (f"$-${abs(x):.{d}f}" if x < 0 else f"+{x:.{d}f}")


def write_tables(grid: pd.DataFrame, pred: pd.DataFrame, out: Path):
    """Supplementary table: predictive properties, low break-even risks, and counts over all theta."""
    names = {"isotonic": "Isotonic (main)", "uncalibrated": "Uncalibrated", "Platt": "Platt scaling",
             "smoothed isotonic": "Smoothed isotonic"}
    L = [r"\begin{table}[p]", r"\centering", r"\small", r"\caption{Calibration maps for GBM-object.}",
         r"\label{tab:calibration_variants}", r"{\scriptsize\setlength{\tabcolsep}{4pt}%",
         r"\textit{(a) Test fold}\par\smallskip",
         r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"Map & PR-AUC & Brier & ECE & Distinct values & Largest tie (\%) \\", r"\midrule"]
    for _, r in pred.iterrows():
        L.append(f"{names[r['variant']]} & {_num(r['pr_auc'])} & {_num(r['brier'])} & {_num(r['ece'])} & "
                 f"{int(r['distinct_values']):,} & {100 * r['largest_tie_share']:.1f} \\\\")
    L += [r"\botrule", r"\end{tabular}", r"\par\bigskip",
          r"\textit{(b) Uniform regime, low break-even risks: Bayes policy minus best rule, per 1,000 items per unit of $e$}"
          r"\par\smallskip",
          r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
          r"$\theta$ & " + " & ".join(names[v] for v in VARIANTS) + r" \\", r"\midrule"]
    t = grid.groupby(["regime", "theta"]).first().reset_index()
    low = t[(t["regime"] == "uniform") & (t["theta"] <= 0.1)]
    for _, r in low.iterrows():
        cells = []
        for v in VARIANTS:
            d, lo, hi = (r[f"{v} vs rule (doc)"], r[f"{v} vs rule lo (doc)"], r[f"{v} vs rule hi (doc)"])
            sig = "*" if (lo > 0 or hi < 0) else ""
            cells.append(f"{_sgn(d / r['e'])}{sig} ({100 * r[f'{v} rate']:.0f}\\%)")
        L.append(f"{r['theta']:.3f} & " + " & ".join(cells) + r" \\")
    L += [r"\botrule", r"\end{tabular}", r"\par\bigskip",
          r"\textit{(c) All 19 break-even risks: number significantly cheaper / costlier, documents; vendors}"
          r"\par\smallskip",
          r"\begin{tabular}{@{}llccr@{}}", r"\toprule",
          r"Regime & Map & vs best rule & vs expected-loss rule & Saving, base case \\", r"\midrule"]
    for regime in ("uniform", "value"):
        d = t[t["regime"] == regime]
        base = grid[(grid["regime"] == regime) & (grid["c"] == BASE_C) & (grid["e"] == BASE_E)].iloc[0]
        for v in VARIANTS:
            def cnt(tag):
                parts = []
                for u in ("doc", "vendor"):
                    lo, hi = d[f"{v} vs {tag} lo ({u})"], d[f"{v} vs {tag} hi ({u})"]
                    parts.append(f"{int((hi < 0).sum())}/{int((lo > 0).sum())}")
                return "; ".join(parts)
            L.append(f"{regime} & {names[v]} & {cnt('rule')} & {cnt('el')} & {_num(base[f'{v} saving'])} \\\\")
    L += [r"\botrule", r"\end{tabular}}",
          r"\par\smallskip{\footnotesize\raggedright\noindent The trained model is the same in every row; only the "
          r"map from its score to a probability changes, each fitted on the calibration fold. Smoothed isotonic: linear "
          r"interpolation between the centres of the isotonic blocks. Largest tie: share of test items with the most "
          r"frequent predicted value. Panel (b): cost difference per 1,000 items divided by $e$, with the share of items "
          r"checked in brackets; * marks 95\% intervals over purchasing documents that exclude zero. Panel (c): counts over "
          r"the 19 distinct values of $\theta=c/e$; saving at the base case ($c=0.1$, $e=0.5$) as a share of the gap "
          r"between no intervention and the oracle.\par}",
          r"\end{table}"]
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "tables/tab_calibration_variants.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B)
