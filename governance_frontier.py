"""Efficient governance frontier versus the risk-floor curve.

Governance adds mandatory review for high-value items (top decile of order value on the
calibration fold) that the Bayes policy would release unreviewed. The paper's curve forces review
of those items in order of risk (a risk floor). Minimising extra cost subject to an exposure
target is a constrained selection problem whose relaxed solution adds items in order of

    expected exposure reduction / expected extra cost = p_i * Cval_i / (c - p_i * e * C_i),

with Cval_i the value-weighted rework cost that defines exposure and C_i the regime's rework cost
(the denominator is positive for items the Bayes policy does not select). Both orderings are
computed from predicted risks only; their realised extra cost and exposure are then measured on
the test fold. At full review both orderings end at the same point, so the price of full review
is the same for any ordering; the comparison matters for intermediate exposure targets such as
the one reached by a risk floor of 0.10.

usage: python -m p2p.governance_frontier <log> <out dir> [--horizon 90]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import OUTCOMES, BuildConfig, build_cases
from .calibration_check import fit_main
from .load import load_log
from .policies import cost_ref, p_bayes, realised_cost, rework_cost
from .run import BASE_C, BASE_E, C_GRID, E_GRID, write_table


def curves(p, y, C, Cval, hv, c, e):
    """Realised extra cost (% of Bayes cost) and exposure along both orderings."""
    act0 = p_bayes(p, C, c, e)
    base_cost = realised_cost(act0, y, C, c, e).sum()
    total_hv = (y * Cval * hv).sum()
    exp0 = (y * Cval * hv * ~act0).sum()
    cand = np.flatnonzero(hv & ~act0)
    denom = np.maximum(c - p[cand] * e * C[cand], 1e-12)
    orders = {"risk floor": cand[np.argsort(-p[cand], kind="stable")],
              "efficient (ratio)": cand[np.argsort(-(p[cand] * Cval[cand]) / denom, kind="stable")]}
    out = {}
    for name, idx in orders.items():
        extra = np.concatenate([[0.0], np.cumsum(c - e * y[idx] * C[idx])])       # realised extra cost
        red = np.concatenate([[0.0], np.cumsum(y[idx] * Cval[idx])])               # realised exposure reduction
        out[name] = pd.DataFrame({"k": np.arange(len(idx) + 1),
                                  "extra_cost_pct": 100 * extra / base_cost,
                                  "exposure": (exp0 - red) / total_hv,
                                  "p_next": np.concatenate([p[idx], [np.nan]])})
    return out


def extra_at(curve, target):
    """Smallest realised extra cost among prefixes whose exposure is at or below the target."""
    ok = curve[curve["exposure"] <= target + 1e-12]
    return float(ok["extra_cost_pct"].min()) if len(ok) else np.nan


def main(log, out_dir, horizon=90, ev=None, q=None):
    out = Path(out_dir)
    for sub in ("results", "tables", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if ev is None:
        ev, q = load_log(log)
    synthetic = bool(q["synthetic"])
    cases = build_cases(ev, BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"]))
    split, MAIN, model = fit_main(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    p, y = model.proba(te), te["y"].values
    v_cut = np.quantile(ca["value"].values, 0.90)
    hv = te["value"].values >= v_cut
    Cval = rework_cost(te, "value", cost_ref(tr, "value"))
    rows, base_curves = [], {}
    for regime in ("uniform", "value"):
        C = rework_cost(te, regime, cost_ref(tr, regime))
        for c in C_GRID:
            for e in E_GRID:
                cv = curves(p, y, C, Cval, hv, c, e)
                rf, ef = cv["risk floor"], cv["efficient (ratio)"]
                at10 = rf[(rf["p_next"] < 0.10) | rf["p_next"].isna()].iloc[0]    # floor 0.10: all p >= 0.10 added
                rec = {"regime": regime, "c": c, "e": e, "theta": round(c / e, 6),
                       "exposure_bayes": float(rf["exposure"].iloc[0]),
                       "floor10_exposure": float(at10["exposure"]), "floor10_extra_pct": float(at10["extra_cost_pct"]),
                       "efficient_extra_pct_same_exposure": extra_at(ef, at10["exposure"]),
                       "full_review_extra_pct": float(rf["extra_cost_pct"].iloc[-1]),
                       "full_review_extra_pct_efficient": float(ef["extra_cost_pct"].iloc[-1])}
                # area between the curves over the exposure range they share (percentage points)
                grid = np.linspace(rf["exposure"].min(), rf["exposure"].max(), 50)
                rec["mean_gap_pp"] = float(np.nanmean([extra_at(rf, g) - extra_at(ef, g) for g in grid]))
                rows.append(rec)
                if c == BASE_C and e == BASE_E:
                    base_curves[regime] = cv
    g = pd.DataFrame(rows)
    g.to_csv(out / "results/governance_frontier.csv", index=False)
    pd.concat([d.assign(regime=r, ordering=o) for r, cv in base_curves.items() for o, d in cv.items()]) \
        .to_csv(out / "results/governance_frontier_base_curves.csv", index=False)
    s = []
    for regime in ("uniform", "value"):
        d = g[g["regime"] == regime]
        b = d[(d["c"] == BASE_C) & (d["e"] == BASE_E)].iloc[0]
        s.append({"Regime": regime,
                  "Floor 0.10, base: extra cost": f"{b['floor10_extra_pct']:.2f}%",
                  "Efficient, same exposure": f"{b['efficient_extra_pct_same_exposure']:.2f}%",
                  "Floor 0.10 over grid: median (max)": f"{d['floor10_extra_pct'].median():.1f}% ({d['floor10_extra_pct'].max():.1f}%)",
                  "Efficient over grid: median (max)": f"{d['efficient_extra_pct_same_exposure'].median():.1f}% "
                                                       f"({d['efficient_extra_pct_same_exposure'].max():.1f}%)",
                  "Full review over grid: max": f"{d['full_review_extra_pct'].max():.1f}%"})
    write_table(pd.DataFrame(s), out / "tables/tab_governance_frontier.tex",
                f"Risk-floor governance against the efficient ordering ({MAIN}). Extra cost is realised test-fold cost "
                "relative to the Bayes policy without mandatory review. Efficient: high-value items added in order of "
                "expected exposure reduction per unit of expected extra cost, evaluated at the exposure that the 0.10 risk "
                "floor reaches. Full review is the same point for every ordering.",
                "tab:governance_frontier", synthetic, "lrrrrr")
    plot(base_curves, out / "figures/fig_governance_frontier.pdf", synthetic)
    print(pd.DataFrame(s).to_string(index=False))
    return g


def plot(base_curves, path, synthetic):
    from . import figures as F
    plt = F.plt

    @F._styled
    def draw():
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True, sharey=True)
        for ax, (regime, cv) in zip(axes, base_curves.items()):
            for (name, d), col, ls in zip(cv.items(), (F.S2, F.S1), ("-", "--")):
                ax.plot(d["extra_cost_pct"], 100 * d["exposure"], color=col, ls=ls, label=name)
            ax.set_title(f"{regime} regime", fontsize=8.5)
            ax.set_xlabel("extra cost (% of Bayes policy)")
        axes[0].set_ylabel("unreviewed high-value exposure (%)")
        axes[0].legend(loc="upper right", fontsize=7)
        F._stamp(fig, synthetic)
        fig.savefig(path)
        fig.savefig(str(path).replace(".pdf", ".png"), dpi=150)
        plt.close(fig)

    draw()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon)
