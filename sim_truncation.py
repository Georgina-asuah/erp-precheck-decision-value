"""Simulation with known truth: history features on a left-truncated extract.

Every vendor has a CONSTANT true probability of a correction within H days, and items arrive at
a constant rate, so nothing in the simulated process changes over time. The extract starts on a
fixed date (as BPIC 2019 starts with purchase orders of 2018), and each correction appears in
the log only after its lag. Any drift of a history feature with calendar time is then an
artefact of how the feature is computed on the extract, not of the process.

The history features are computed by the study's own code (build._history_variant) for every
combination of the three v1 -> v2 changes. For each decision month the simulation reports the
bias of the vendor rate against the true probability and the level of the activity counts, and
the Kolmogorov-Smirnov statistic between early (January-April) and late (August-October)
decisions, which mimics the training-versus-test comparison of the paper.

Lags within the horizon follow a log-normal fitted to the lag CDF reported for BPIC 2019
(F(7) = 0.36, F(30) = 0.68, F(60) = 0.91). A small share of items also receives a late
correction after the horizon (lag 90-300 days), as cancelled invoice receipts do in BPIC 2019;
these count only when all correction events are used (v1 event set).

No BPIC data are used. usage: python -m p2p.sim_truncation <out dir> [--reps 5]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .build import OUTCOMES, BuildConfig, _history_variant
from .history_ablation import V1, V2, all_variants, variant_name
from .run import fmt, write_table

H = 90
START, LAST_DECISION, LOG_END = "2018-01-01", "2018-10-31", "2019-01-17"
LAG_MU, LAG_SIGMA = 2.58, 1.755          # log-normal matched to F(7), F(30), F(60) of BPIC 2019


def simulate(seed=0, n_vendors=400, n_creators=120, items_per_day=150, late_share=0.04):
    rng = np.random.default_rng(seed)
    start, last = pd.Timestamp(START), pd.Timestamp(LAST_DECISION)
    days = (last - start).days + 1
    n = rng.poisson(items_per_day * days)
    t0 = start + pd.to_timedelta(np.sort(rng.uniform(0, days, n)), unit="D")
    w = rng.lognormal(0, 1.2, n_vendors)                           # vendor volume, constant over time
    vendor = rng.choice(n_vendors, n, p=w / w.sum())
    p_true = rng.beta(2, 14, n_vendors)                             # mean 0.125, constant over time
    creator = rng.integers(0, n_creators, n)
    y = rng.random(n) < p_true[vendor]
    lag = rng.lognormal(LAG_MU, LAG_SIGMA, n)
    while (bad := lag > H).any():                                   # within-horizon lags
        lag[bad] = rng.lognormal(LAG_MU, LAG_SIGMA, bad.sum())
    late = rng.random(n) < late_share
    late_lag = rng.uniform(H, 300, n)
    case = np.array([f"c{i:07d}" for i in range(n)])
    cases = pd.DataFrame({"t0": t0, "vendor": [f"v{v}" for v in vendor],
                          "creator": [f"u{c}" for c in creator], "p_true": p_true[vendor], "y": y.astype(int)},
                         index=pd.Index(case, name="case"))
    ev = [pd.DataFrame({"case": case, "activity": "Create Purchase Order Item", "ts": t0}),
          pd.DataFrame({"case": case[y], "activity": "Change Price",
                        "ts": t0[y] + pd.to_timedelta(lag[y], unit="D")}),
          pd.DataFrame({"case": case[late], "activity": "Cancel Invoice Receipt",
                        "ts": t0[late] + pd.to_timedelta(late_lag[late], unit="D")})]
    ev = pd.concat(ev, ignore_index=True)
    ev = ev[ev["ts"] <= pd.Timestamp(LOG_END)].sort_values("ts", kind="mergesort")
    return ev, cases.sort_values("t0", kind="mergesort")


def run_rep(seed):
    ev, cases0 = simulate(seed)
    month = cases0["t0"].dt.to_period("M").astype(str)
    early = cases0["t0"] < "2018-05-01"
    late = cases0["t0"] >= "2018-08-01"
    monthly, summary = [], []
    for parts in all_variants():
        cases = cases0.copy()
        cfg = BuildConfig(horizon_days=H, rework=OUTCOMES["correction"], history="variant", history_parts=parts)
        _history_variant(ev, cases, cfg)
        name = variant_name(parts)
        err = cases["vendor_hist_rate"] - cases["p_true"]
        g = pd.DataFrame({"month": month, "err": err, "rate": cases["vendor_hist_rate"], "true": cases["p_true"],
                          "vendor_act": cases["vendor_hist_n"], "creator_act": cases["creator_hist_n"]})
        m = g.groupby("month").agg(bias=("err", "mean"), rate=("rate", "mean"), true=("true", "mean"),
                                   vendor_act=("vendor_act", "mean"), creator_act=("creator_act", "mean"),
                                   n=("err", "size")).reset_index()
        monthly.append(m.assign(variant=name, seed=seed, **parts))
        summary.append({"variant": name, "seed": seed, **parts,
                        "bias_early": float(err[early].mean()), "bias_late": float(err[late].mean()),
                        "rel_bias_early": float(err[early].mean() / cases.loc[early, "p_true"].mean()),
                        "rel_bias_late": float(err[late].mean() / cases.loc[late, "p_true"].mean()),
                        "corr_with_truth_late": float(np.corrcoef(cases.loc[late, "vendor_hist_rate"],
                                                                  cases.loc[late, "p_true"])[0, 1]),
                        "ks_rate_early_late": float(ks_2samp(cases.loc[early, "vendor_hist_rate"],
                                                             cases.loc[late, "vendor_hist_rate"]).statistic),
                        "ks_vendor_act_early_late": float(ks_2samp(cases.loc[early, "vendor_hist_n"],
                                                                   cases.loc[late, "vendor_hist_n"]).statistic),
                        "ks_creator_act_early_late": float(ks_2samp(cases.loc[early, "creator_hist_n"],
                                                                    cases.loc[late, "creator_hist_n"]).statistic),
                        "ks_true_risk_early_late": float(ks_2samp(cases.loc[early, "p_true"],
                                                                  cases.loc[late, "p_true"]).statistic)})
    return pd.concat(monthly, ignore_index=True), pd.DataFrame(summary)


def main(out_dir, reps=5):
    out = Path(out_dir)
    for sub in ("results", "tables", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    parts = [run_rep(s) for s in range(reps)]
    monthly = pd.concat([p[0] for p in parts], ignore_index=True)
    summary = pd.concat([p[1] for p in parts], ignore_index=True)
    monthly.to_csv(out / "results/sim_truncation_monthly.csv", index=False)
    summary.to_csv(out / "results/sim_truncation_summary.csv", index=False)
    num = summary.select_dtypes("number").columns.drop("seed")
    s = summary.groupby("variant", sort=False)[list(num)].agg(["mean", "min", "max"])

    def mr(col, d=3, pct=False):
        f = (lambda x: f"{100 * x:+.0f}%") if pct else (lambda x: fmt(x, d))
        return [f"{f(s.loc[v, (col, 'mean')])} ({f(s.loc[v, (col, 'min')])} to {f(s.loc[v, (col, 'max')])})"
                if reps > 1 else f(s.loc[v, (col, "mean")]) for v in s.index]

    tab = pd.DataFrame({
        "Variant": s.index,
        "Relative bias of vendor rate, Jan-Apr": mr("rel_bias_early", pct=True),
        "Relative bias, Aug-Oct": mr("rel_bias_late", pct=True),
        "KS rate early-late": mr("ks_rate_early_late", 2),
        "KS vendor activity early-late": mr("ks_vendor_act_early_late", 2),
        "KS creator activity early-late": mr("ks_creator_act_early_late", 2),
    })
    write_table(tab, out / "tables/tab_sim_truncation.tex",
                f"Simulation with a stationary process observed from a fixed start date ({reps} replications; mean, "
                "with minimum to maximum in brackets). True vendor risks and arrival rates are constant, so any "
                "difference between early (January-April) and late (August-October) decisions is created by the "
                "feature construction. Relative bias = mean of (vendor rate minus true probability of a correction "
                "within 90 days) divided by the mean true probability. KS = two-sample Kolmogorov-Smirnov statistic "
                f"between early and late decisions; for the true risk it averages "
                f"{summary['ks_true_risk_early_late'].mean():.2f}. Under v2 the rates are nearly unbiased throughout, but "
                "early rates are less dispersed because vendors have less history and their rates are shrunk more "
                "towards the global rate; this, not bias, explains the remaining KS statistic of the rate.",
                "tab:sim_truncation", False, "lrrrrr")
    plot(monthly, out / "figures/fig_sim_truncation.pdf")
    print(tab.to_string(index=False))
    return monthly, summary


def plot(monthly, path):
    from . import figures as F
    plt = F.plt

    @F._styled
    def draw():
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
        m = monthly.groupby(["variant", "month"], sort=False)[["bias", "true", "vendor_act"]].mean().reset_index()
        show = [(variant_name(V1), F.S2, "o", "-"),
                (variant_name({**V1, "rate": "maturity"}), F.S3, "^", ":"),
                (variant_name(V2), F.S1, "s", "--")]
        for name, col, mk, ls in show:
            d = m[m["variant"] == name]
            axes[0].plot(d["month"], 100 * d["bias"] / d["true"], color=col, marker=mk, ms=4, ls=ls, label=name)
        axes[0].axhline(0, color=F.INK2, lw=0.8)
        axes[0].set_ylabel("relative bias of vendor rate (%)")
        for name, col, mk, ls, lab in ((variant_name(V1), F.S2, "o", "-", "cumulative (v1)"),
                                       (variant_name(V2), F.S1, "s", "--", "previous 30 days (v2)")):
            d = m[m["variant"] == name]
            axes[1].plot(d["month"], d["vendor_act"], color=col, marker=mk, ms=4, ls=ls, label=lab)
        axes[1].set_ylabel("mean log(1 + vendor activity)")
        for ax in axes:
            ax.tick_params(axis="x", rotation=45)
            ax.set_xlabel("decision month")
            ax.legend(loc="best", fontsize=7)
        fig.savefig(path)
        fig.savefig(str(path).replace(".pdf", ".png"), dpi=150)
        plt.close(fig)

    draw()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    main(a.out, a.reps)
