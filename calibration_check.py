"""Calibration diagnostics for the decision rule.

1. Reliability with uncertainty: 15 equal-mass bins of the calibrated test-fold risk, with the
   observed rate per bin and a 95% interval from a bootstrap over the registered clusters.
2. Does miscalibration change decisions? For every distinct theta = c/e of the cost grid and
   both regimes, the Bayes decisions p*C > theta are compared with the decisions obtained when
   (a) the top bin's risk is replaced by its observed test rate, and (b) every bin's risk is
   replaced by its observed test rate. Both use test labels, so they are diagnostics, not
   policies: (b) is what perfect calibration on the test fold would change. Reported: share of
   decisions flipped and the change in cost per 1,000 items (per unit of e).
3. Isotonic ties: the number of distinct calibrated values, the largest block of items sharing
   one value, and the intervention rate as a function of theta in the uniform regime, which
   shows the plateaus that a tie creates (39.4% for every threshold 0.067-0.10).

usage: python -m p2p.calibration_check <log> <out dir> [--horizon 90] [--B 300]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .build import OUTCOMES, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, chrono_split, make_model
from .policies import bootstrap_unit, cluster_codes, cost_ref, register_test_clusters, rework_cost
from .run import C_GRID, E_GRID, fmt, write_table

BINS = 15


def fit_main(cases):
    split = chrono_split(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    num, cat = feature_sets(cases)["object"]
    best = None
    for kind, key in (("logreg", "LR-object"), ("lgbm", "GBM-object")):
        m = Calibrated(make_model(kind, num, cat), num, cat).fit(tr).calibrate(ca)
        ap = average_precision_score(ca["y"], m.raw(ca))
        if best is None or ap > best[0]:
            best = (ap, key, m)
    return split, best[1], best[2]


def equal_mass_bins(p, bins=BINS):
    order = np.argsort(p, kind="stable")
    b = np.empty(len(p), int)
    for k, chunk in enumerate(np.array_split(order, bins)):
        b[chunk] = k
    return b


def reliability(y, p, b, B, seed=0):
    rng = np.random.default_rng(seed)
    codes = cluster_codes(len(y))
    K = b.max() + 1
    obs = np.bincount(b, weights=y, minlength=K) / np.bincount(b, minlength=K)
    pred = np.bincount(b, weights=p, minlength=K) / np.bincount(b, minlength=K)
    if codes is None:
        codes = np.arange(len(y))
    G = codes.max() + 1
    # per cluster and bin: sums of y and counts, so a replicate is a weighted sum
    idx = codes * K + b
    ys = np.bincount(idx, weights=y, minlength=G * K).reshape(G, K)
    ns = np.bincount(idx, minlength=G * K).reshape(G, K).astype(float)
    reps = np.empty((B, K))
    for r in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        reps[r] = (w @ ys) / np.maximum(w @ ns, 1)
    return pd.DataFrame({"bin": np.arange(K), "mean_predicted": pred, "observed": obs,
                         "observed_lo": np.percentile(reps, 2.5, axis=0),
                         "observed_hi": np.percentile(reps, 97.5, axis=0),
                         "n": np.bincount(b, minlength=K)})


def main(log, out_dir, horizon=90, B=300, ev=None, q=None):
    out = Path(out_dir)
    for sub in ("results", "tables", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if ev is None:
        ev, q = load_log(log)
    synthetic = bool(q["synthetic"])
    cases = build_cases(ev, BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"]))
    split, MAIN, model = fit_main(cases)
    tr, te = split["train"], split["test"]
    register_test_clusters(te)
    y = te["y"].values
    p = model.proba(te)
    p_raw = model.raw(te)
    b = equal_mass_bins(p)
    rel = reliability(y, p, b, B)
    rel_raw = reliability(y, p_raw, equal_mass_bins(p_raw), B)
    pd.concat([rel.assign(scores="isotonic"), rel_raw.assign(scores="uncalibrated")]).assign(model=MAIN) \
        .to_csv(out / "results/reliability_bins.csv", index=False)

    top = b == b.max()
    p_top = np.where(top, rel["observed"].iloc[-1], p)
    p_all = rel["observed"].values[b]
    thetas = sorted({round(c / e, 6) for c in C_GRID for e in E_GRID})
    rows = []
    for regime in ("uniform", "value"):
        C = rework_cost(te, regime, cost_ref(tr, regime))
        for th in thetas:
            base = p * C > th
            for lab, q_ in (("top bin at observed rate", p_top), ("all bins at observed rates", p_all)):
                alt = q_ * C > th
                # cost per unit of e: a*(theta - y*C) + y*C, so the difference is (alt-base)*(theta - y*C)
                dcost = ((alt.astype(int) - base.astype(int)) * (th - y * C)).mean() * 1000
                rows.append({"regime": regime, "theta": th, "variant": lab, "intervention_rate": base.mean(),
                             "flipped_share": float((alt != base).mean()),
                             "flipped_in_top_bin_share": float(((alt != base) & top).mean()),
                             "cost_change_per_1000_per_e": float(dcost)})
    flips = pd.DataFrame(rows)
    flips.to_csv(out / "results/calibration_flips.csv", index=False)

    vals, counts = np.unique(np.round(p, 12), return_counts=True)
    k = counts.argmax()
    ties = {"model": MAIN, "distinct_calibrated_values": int(len(vals)),
            "largest_tie_share": float(counts[k] / len(p)), "largest_tie_value": float(vals[k]),
            "top_bin_mean_predicted": float(rel["mean_predicted"].iloc[-1]),
            "top_bin_observed": float(rel["observed"].iloc[-1]),
            "top_bin_observed_ci": [float(rel["observed_lo"].iloc[-1]), float(rel["observed_hi"].iloc[-1])]}
    rate_curve = pd.DataFrame({"theta": np.round(np.linspace(0.005, 0.5, 100), 4)})
    rate_curve["intervention_rate_uniform"] = [(p > t).mean() for t in rate_curve["theta"]]
    rate_curve.to_csv(out / "results/intervention_rate_by_theta.csv", index=False)
    pd.Series(ties).to_json(out / "results/calibration_ties.json", indent=1)

    s = flips.groupby(["regime", "variant"]).agg(
        max_flipped=("flipped_share", "max"), median_flipped=("flipped_share", "median"),
        max_abs_cost=("cost_change_per_1000_per_e", lambda v: np.abs(v).max()),
        min_cost=("cost_change_per_1000_per_e", "min")).reset_index()
    write_table(pd.DataFrame({
        "Regime": s["regime"], "Risk replaced by": s["variant"],
        "Decisions flipped, median (max)": [f"{100 * a:.1f}% ({100 * m:.1f}%)" for a, m in zip(s["median_flipped"], s["max_flipped"])],
        "Largest cost change per 1,000 (per unit e)": s["max_abs_cost"].map(lambda v: fmt(v, 2)),
        "Largest saving per 1,000 (per unit e)": s["min_cost"].map(lambda v: fmt(-v, 2))}),
        out / "tables/tab_calibration_flips.tex",
        f"Effect of calibration error on decisions ({MAIN}, test fold, the {len(thetas)} distinct values of "
        "$\\theta=c/e$ in the cost grid). The calibrated risk is replaced by the observed test-fold rate of its bin "
        f"(15 equal-mass bins), for the top bin only or for all bins; this uses test labels and is a diagnostic. "
        f"Top bin: predicted {ties['top_bin_mean_predicted']:.3f}, observed {ties['top_bin_observed']:.3f} "
        f"[{ties['top_bin_observed_ci'][0]:.3f}, {ties['top_bin_observed_ci'][1]:.3f}] (bootstrap over {bootstrap_unit()}). "
        f"The isotonic map has {ties['distinct_calibrated_values']} distinct values; the largest tie holds "
        f"{100 * ties['largest_tie_share']:.1f}\\% of test items at a risk of {ties['largest_tie_value']:.3f}.",
        "tab:calibration_flips", synthetic, "llrrr")
    plot(rel, rel_raw, rate_curve, out / "figures/fig_reliability_ci.pdf", synthetic)
    print(s.to_string(index=False)); print(ties)
    return rel, flips, ties


def plot(rel, rel_raw, rate_curve, path, synthetic):
    from . import figures as F
    plt = F.plt

    @F._styled
    def draw():
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
        ax = axes[0]
        hi = max(rel["observed_hi"].max(), rel["mean_predicted"].max(), rel_raw["mean_predicted"].max()) * 1.05
        ax.plot([0, hi], [0, hi], color=F.INK2, lw=0.8)
        for r, col, mk, lab in ((rel_raw, F.S2, "o", "uncalibrated"), (rel, F.S1, "s", "isotonic")):
            ax.errorbar(r["mean_predicted"], r["observed"],
                        yerr=[r["observed"] - r["observed_lo"], r["observed_hi"] - r["observed"]],
                        color=col, marker=mk, ms=3.5, lw=1.0, capsize=2, label=lab)
        ax.set_xlabel("mean predicted risk (bin)"); ax.set_ylabel("observed rate (95% interval)")
        ax.legend(loc="upper left", fontsize=7)
        ax = axes[1]
        ax.step(rate_curve["theta"], 100 * rate_curve["intervention_rate_uniform"], where="post", color=F.S1)
        ax.set_xlabel(r"break-even risk $\theta = c/e$"); ax.set_ylabel("intervention rate, uniform (%)")
        F._stamp(fig, synthetic)
        fig.savefig(path)
        fig.savefig(str(path).replace(".pdf", ".png"), dpi=150)
        plt.close(fig)

    draw()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90); ap.add_argument("--B", type=int, default=300)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B)
