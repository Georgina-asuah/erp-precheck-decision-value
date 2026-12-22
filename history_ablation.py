"""History-feature ablation and label-free shift check.

The revised (v2) history features differ from the pre-specified ones (v1) in three ways:

  events    which correction events are counted: all of them (v1), or only those within the
            horizon H of an item in the sample (v2);
  rate      the denominator of the history rate: earlier items (v1), or earlier items weighted by
            the share of their correction risk that has had time to appear (v2, maturity adjustment);
  activity  the activity count: items since the start of the log (v1), or items in the previous
            30 days (v2).

This module rebuilds the features for all 2^3 combinations and re-runs the base case for each,
so the effect of every change can be read separately.

It also reports, for every variant, the two-sample Kolmogorov-Smirnov statistic of each history
feature between the TRAINING and CALIBRATION folds. Both folds lie before the deployment time T,
so this check needs no test labels and no test features: it shows whether the drift of a
feature specification is visible before the test fold is touched (the features were revised
during the study after results for v1 were known; see the paper's Limitations). Train-versus-test
statistics are reported next to it for comparison.

usage: python -m p2p.history_ablation <log> <out dir> [--horizon 90] [--B 300]
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score

from .build import OUTCOMES, BuildConfig, build_cases, feature_sets
from .load import load_log
from .models import Calibrated, chrono_split, make_model, pred_metrics
from .policies import bootstrap_unit, normalised_saving, paired_bootstrap, register_test_clusters
from .run import BASE_C, BASE_E, EL_RULE, Ctx, best_rule, evaluate_policies, fmt, write_table

HIST = ["vendor_hist_n", "creator_hist_n", "vendor_hist_rate", "creator_hist_rate"]
REFERENCE = ["log_value", "n_prefix_events"]          # item features, identical in every variant
CHOICES = {"events": ("all", "horizon"), "rate": ("raw", "maturity"), "activity": ("cumulative", "window30")}
V1 = {"events": "all", "rate": "raw", "activity": "cumulative"}
V2 = {"events": "horizon", "rate": "maturity", "activity": "window30"}


def variant_name(parts: dict) -> str:
    if parts == V1:
        return "v1 (pre-specified)"
    if parts == V2:
        return "v2 (main)"
    changed = [k for k in CHOICES if parts[k] != V1[k]]
    label = {"events": "event filter", "rate": "maturity rates", "activity": "30-day activity"}
    return "v1 + " + " + ".join(label[k] for k in changed)


def all_variants():
    out = []
    for ev_, ra, ac in itertools.product(*CHOICES.values()):
        out.append({"events": ev_, "rate": ra, "activity": ac})
    # order: v1 first, single changes, pairs, v2 last
    return sorted(out, key=lambda p: sum(p[k] != V1[k] for k in CHOICES))


def shift_stats(split, feats):
    tr, ca, te = split["train"], split["calib"], split["test"]
    rows = []
    for f in feats:
        if f not in tr:
            continue
        rows.append({"feature": f,
                     "ks_train_calib": float(ks_2samp(tr[f], ca[f]).statistic),
                     "ks_train_test": float(ks_2samp(tr[f], te[f]).statistic)})
    return rows


def evaluate_variant(cases, B):
    split = chrono_split(cases)
    tr, ca, te = split["train"], split["calib"], split["test"]
    register_test_clusters(te)
    fsets = feature_sets(cases)
    num, cat = fsets["object"]
    preds, rows = {}, []
    for kind, key in (("logreg", "LR-object"), ("lgbm", "GBM-object")):
        m = Calibrated(make_model(kind, num, cat), num, cat).fit(tr).calibrate(ca)
        preds[key] = {"te_raw": m.raw(te), "te_cal": m.proba(te), "ca_raw": m.raw(ca), "ca_cal": m.proba(ca)}
    cal_ap = {k: average_precision_score(ca["y"].values, v["ca_raw"]) for k, v in preds.items()}
    selected = max(cal_ap, key=cal_ap.get)
    for key in preds:
        met = pred_metrics(te["y"].values, preds[key]["te_cal"])
        rec = {"model": key, "calib_pr_auc_raw": cal_ap[key], "test_pr_auc": met["pr_auc"],
               "test_roc_auc": met["roc_auc"], "selected_on_calibration_fold": key == selected}
        for regime in ("uniform", "value"):
            ctx = Ctx(split, fsets, regime)
            pol = evaluate_policies(ctx, {key: preds[key]}, BASE_C, BASE_E, key)
            br = best_rule(ctx, BASE_C, BASE_E)
            never = pol["No intervention"][1].mean()
            orac = pol["Oracle (perfect information)"][1].mean()
            ml = pol[f"ML-Bayes {key}"][1]
            pb = paired_bootstrap(ml, pol[br][1], B=B)
            pe = paired_bootstrap(ml, pol[EL_RULE][1], B=B)
            rec.update({f"{regime}_best_rule": br,
                        f"{regime}_ml_saving": normalised_saving(ml.mean(), never, orac),
                        f"{regime}_rule_saving": normalised_saving(pol[br][1].mean(), never, orac),
                        f"{regime}_el_saving": normalised_saving(pol[EL_RULE][1].mean(), never, orac),
                        f"{regime}_ml_vs_rule": 1000 * pb["diff"], f"{regime}_ml_vs_rule_lo": 1000 * pb["lo"],
                        f"{regime}_ml_vs_rule_hi": 1000 * pb["hi"],
                        f"{regime}_ml_vs_el": 1000 * pe["diff"], f"{regime}_ml_vs_el_lo": 1000 * pe["lo"],
                        f"{regime}_ml_vs_el_hi": 1000 * pe["hi"]})
        rows.append(rec)
    return rows, shift_stats(split, HIST + REFERENCE)


def main(log, out_dir, horizon=90, B=300, ev=None, synthetic=None):
    out = Path(out_dir)
    for sub in ("results", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if ev is None:
        ev, q = load_log(log)
        synthetic = q["synthetic"]
    res, shift = [], []
    for parts in all_variants():
        t = time.time()
        name = variant_name(parts)
        cfg = BuildConfig(horizon_days=horizon, rework=OUTCOMES["correction"], history="variant",
                          history_parts=parts)
        cases = build_cases(ev, cfg)
        rows, srows = evaluate_variant(cases, B)
        for r in rows:
            res.append({"variant": name, **parts, **r})
        for r in srows:
            shift.append({"variant": name, **parts, **r})
        g = [r for r in rows if r["model"] == "GBM-object"][0]
        print(f"{name:45s} GBM PR-AUC calib {g['calib_pr_auc_raw']:.3f} test {g['test_pr_auc']:.3f} "
              f"uniform ML-rule {g['uniform_ml_vs_rule']:+.2f}  ({time.time() - t:.0f}s)", flush=True)
    res, shift = pd.DataFrame(res), pd.DataFrame(shift)
    res.to_csv(out / "results/history_ablation.csv", index=False)
    shift.to_csv(out / "results/history_shift.csv", index=False)
    write_tables(res, shift, out, bool(synthetic))
    return res, shift


def write_tables(res, shift, out, synthetic):
    unit = bootstrap_unit()

    def mark(parts_row, k):
        return "v2" if parts_row[k] == V2[k] else "v1"

    def cell(d, lo, hi):
        return f"{d:+.1f}" + ("*" if (hi < 0 or lo > 0) else "")

    act = shift[shift["feature"].isin(["vendor_hist_n", "creator_hist_n"])].groupby("variant", sort=False)
    rate = shift[shift["feature"].isin(["vendor_hist_rate", "creator_hist_rate"])].groupby("variant", sort=False)
    ks = pd.DataFrame({"act_calib": act["ks_train_calib"].max(), "act_test": act["ks_train_test"].max(),
                       "rate_calib": rate["ks_train_calib"].max(), "rate_test": rate["ks_train_test"].max()})
    g = res[res["model"] == "GBM-object"].set_index("variant")
    lr = res[res["model"] == "LR-object"].set_index("variant")
    sel = res[res["selected_on_calibration_fold"]].set_index("variant")["model"]
    order = list(dict.fromkeys(res["variant"]))
    tab = pd.DataFrame({
        "Variant": order,
        "Events": [mark(g.loc[v], "events") for v in order],
        "Rate": [mark(g.loc[v], "rate") for v in order],
        "Activity": [mark(g.loc[v], "activity") for v in order],
        "KS activity train-calib.": [fmt(ks.loc[v, "act_calib"], 2) for v in order],
        "KS activity train-test": [fmt(ks.loc[v, "act_test"], 2) for v in order],
        "KS rate train-calib.": [fmt(ks.loc[v, "rate_calib"], 2) for v in order],
        "PR-AUC GBM calib. / test": [f"{fmt(g.loc[v, 'calib_pr_auc_raw'])} / {fmt(g.loc[v, 'test_pr_auc'])}" for v in order],
        "PR-AUC LR calib. / test": [f"{fmt(lr.loc[v, 'calib_pr_auc_raw'])} / {fmt(lr.loc[v, 'test_pr_auc'])}" for v in order],
        "Selected": [sel.loc[v].split("-")[0] for v in order],
        "GBM-rule unif.": [cell(g.loc[v, "uniform_ml_vs_rule"], g.loc[v, "uniform_ml_vs_rule_lo"],
                                g.loc[v, "uniform_ml_vs_rule_hi"]) for v in order],
        "GBM-rule value": [cell(g.loc[v, "value_ml_vs_rule"], g.loc[v, "value_ml_vs_rule_lo"],
                                g.loc[v, "value_ml_vs_rule_hi"]) for v in order],
    })
    write_table(tab, out / "tables/tab_history_ablation.tex",
                "History-feature ablation. Each row applies a subset of the three changes from the pre-specified (v1) "
                "to the revised (v2) history features: Events = correction events counted (v1 all, v2 within the horizon); "
                "Rate = denominator of the history rate (v1 earlier items, v2 maturity-adjusted exposure); Activity = "
                "activity count (v1 since log start, v2 previous 30 days). KS = largest two-sample Kolmogorov-Smirnov "
                "statistic over the vendor and creator features, between training and calibration folds (both before "
                "deployment, no test data used) and between training and test folds. Selected = learner with the higher "
                "raw PR-AUC on the calibration fold. Differences: Bayes policy minus best tuned rule in cost per 1,000 "
                f"items ($c={BASE_C}$, $e={BASE_E}$); * marks 95\\% intervals (paired bootstrap over {unit}) that exclude zero.",
                "tab:history_ablation", synthetic, "llllrrrrrlrr")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=90); ap.add_argument("--B", type=int, default=300)
    a = ap.parse_args()
    main(a.log, a.out, a.horizon, a.B)
