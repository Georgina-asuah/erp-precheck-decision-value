"""Static publication figures (PDF). Colours follow a validated categorical order
(blue, orange, aqua) with neutral ink for text; identity is also carried by
markers and line styles so the figures survive greyscale printing."""
from __future__ import annotations

import os
import sys

import matplotlib

# Use the file-only backend for command-line runs, but never inside Jupyter/Colab:
# switching backends there would silently stop plt.show() from displaying figures.
if "ipykernel" not in sys.modules and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DIVERGE = LinearSegmentedColormap.from_list("div", [S1, "#f2f1ee", S2])

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.6, "savefig.bbox": "tight",
}


def _styled(fn):
    """Apply the paper style only while a figure is drawn; global settings stay untouched."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        with plt.rc_context(STYLE):
            return fn(*a, **k)
    return wrapper


def _stamp(fig, synthetic):
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC PIPELINE TEST", ha="center", va="center", fontsize=22,
                 color="#c0bfba", alpha=0.45, rotation=20, zorder=0)


@_styled
def sensitivity_heatmaps(grid, path, synthetic):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    vmax = float(np.nanmax(np.abs(grid["ml_vs_rule"]))) or 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    for ax, regime in zip(axes, ("uniform", "value")):
        g = grid[grid["regime"] == regime]
        piv = g.pivot(index="e", columns="c", values="ml_vs_rule").sort_index(ascending=False)
        lo = g.pivot(index="e", columns="c", values="ml_vs_rule_lo").sort_index(ascending=False)
        hi = g.pivot(index="e", columns="c", values="ml_vs_rule_hi").sort_index(ascending=False)
        im = ax.imshow(piv.values, cmap=DIVERGE, norm=norm, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [f"{e:g}" for e in piv.index])
        ax.set_xlabel("intervention cost $c$")
        ax.set_ylabel("assumed effectiveness $e$")
        ax.set_title(f"{regime} rework cost", color=INK, fontsize=9)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                sig = hi.values[i, j] < 0 or lo.values[i, j] > 0
                ax.text(j, i, f"{piv.values[i, j]:+.1f}" + ("*" if sig else ""), ha="center",
                        va="center", fontsize=7, color=INK)
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label("ML minus best rule, cost per 1,000 cases\n(negative = ML cheaper; * = 95% CI excludes 0)\n$c$ relative to mean rework cost")
    _stamp(fig, synthetic)
    fig.savefig(path)
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=150)
    plt.close(fig)


@_styled
def drift_plot(drift, path, synthetic):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    styles = {"static": (S1, "o", "-"), "recalibrated": (S2, "s", "--"), "retrained": (S3, "^", ":")}
    for name, (col, mk, ls) in styles.items():
        d = drift[drift["strategy"] == name]
        if d.empty:
            continue
        axes[0].plot(d["month"], d["ece"], color=col, marker=mk, ms=4, ls=ls, label=name)
        axes[1].plot(d["month"], d["saving"], color=col, marker=mk, ms=4, ls=ls, label=name)
    axes[0].set_ylabel("expected calibration error")
    axes[1].set_ylabel("normalised saving")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("test month")
    axes[1].legend(loc="best")
    _stamp(fig, synthetic)
    fig.savefig(path)
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=150)
    plt.close(fig)


@_styled
def governance_plot(gov, path, synthetic):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    for ax, regime in zip(axes, ("uniform", "value")):
        d = gov[gov["regime"] == regime]
        g = d[d["policy"] != "Rule: order value"].sort_values("unreviewed_highvalue_exposure")
        ax.plot(100 * g["unreviewed_highvalue_exposure"], g["cost_per_1000"], color=S1, marker="o", ms=4,
                label="Bayes + mandatory high-value review")
        # points with identical outcomes are labelled once, by the lowest floor
        g = g.assign(ex=g["unreviewed_highvalue_exposure"].round(6), co=g["cost_per_1000"].round(6))
        rr = d[d["policy"] == "Rule: order value"]
        ax.scatter(100 * rr["unreviewed_highvalue_exposure"], rr["cost_per_1000"], color=S2, marker="s",
                   s=28, zorder=3, label="order-value rule (tuned)")
        ax.relim(); ax.autoscale_view()
        ax.set_xlim(ax.get_xlim()); ax.set_ylim(ax.get_ylim())   # freeze limits before placing labels
        placed = []   # label positions in axes-fraction coordinates (layout-independent)
        for (ex, co), grp in g.groupby(["ex", "co"], sort=False):
            fl = grp["p_floor"].min()
            lab = "no floor" if fl > 1 else (f"floor {fl:g}" if len(grp) == 1 else f"floor $\\geq${fl:g} / none")
            fx, fy = ax.transLimits.transform((100 * ex, co))
            ty = fy + 0.03
            while any(abs(fx - qx) < 0.22 and abs(ty - qy) < 0.055 for qx, qy in placed):
                ty -= 0.06   # move below earlier labels until it no longer overlaps
            placed.append((fx, ty))
            ax.annotate(lab, (100 * ex, co), xytext=(fx + 0.03, ty), textcoords="axes fraction",
                        fontsize=6.5, color=INK2, va="bottom")
        ax.set_title(f"{regime} rework cost", color=INK, fontsize=9)
        ax.set_xlabel("unreviewed high-value rework exposure (%)")
        ax.set_ylabel("cost per 1,000 cases")
    axes[0].legend(loc="best", fontsize=7)
    _stamp(fig, synthetic)
    fig.savefig(path)
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=150)
    plt.close(fig)


@_styled
def reliability(y, p_raw, p_cal, path, synthetic, bins=15):
    fig, ax = plt.subplots(figsize=(3.4, 3.0), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="-", label="perfect calibration")
    for p, col, mk, lab in ((p_raw, S2, "s", "uncalibrated"), (p_cal, S1, "o", "isotonic")):
        order = np.argsort(p)
        ch = [c for c in np.array_split(order, bins) if len(c)]
        ax.plot([p[c].mean() for c in ch], [y[c].mean() for c in ch], color=col, marker=mk, ms=4, label=lab)
    ax.set_xlabel("mean predicted risk")
    ax.set_ylabel("observed rework rate")
    ax.legend(loc="upper left", fontsize=7)
    _stamp(fig, synthetic)
    fig.savefig(path)
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=150)
    plt.close(fig)
