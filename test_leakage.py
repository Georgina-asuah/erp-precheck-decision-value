"""Leakage test: features of a case must not change when every event after the
case's decision time is deleted from the log.

Truncating the log at time T and rebuilding must reproduce, for every case
decided before T, exactly the same feature values as the full log does.
Run:  python -m pytest -q tests/test_leakage.py   (from repo root, PYTHONPATH=src)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from p2p.build import BuildConfig, build_cases, feature_sets  # noqa: E402
from p2p.load import load_log  # noqa: E402

LOG = os.environ.get("P2P_LOG", os.path.join(os.path.dirname(__file__), "..", "data", "SYNTHETIC_p2p_log.csv"))


def _features(ev, H, ref_cut):
    # the rework-lag CDF is a fitted nuisance quantity estimated from early data;
    # hold its reference date fixed so the test isolates per-case information
    cfg = BuildConfig(horizon_days=H, lag_ref_cut=str(ref_cut))
    # disable censoring so cases near the cut stay comparable; labels are not compared
    ev = ev.copy()
    cases = build_cases(pd.concat([ev, _sentinel(ev)]), cfg)
    num, cat = feature_sets(cases)["object"]
    return cases.set_index("case_id")[num + cat + ["t0"]]


def _sentinel(ev):
    """Far-future dummy event so the robust log end never censors test cases."""
    row = ev.iloc[[0]].copy()
    row["case"] = "__sentinel__"
    row["activity"] = "__none__"
    row["ts"] = ev["ts"].max() + pd.Timedelta(days=3650)
    return pd.concat([row] * max(10, int(len(ev) * 0.002)))


def test_no_future_information():
    ev, _ = load_log(LOG)
    T = ev["ts"].quantile(0.6)
    t0 = ev[ev["activity"] == "Create Purchase Order Item"].groupby("case")["ts"].min()
    ref_cut = t0.quantile(0.40)
    assert ref_cut < T  # the CDF reference period ends before the truncation time
    full = _features(ev, 90, ref_cut)
    trunc = _features(ev[ev["ts"] <= T], 90, ref_cut)
    common = trunc.index[trunc["t0"] <= T].intersection(full.index)
    assert len(common) > 100
    a, b = full.loc[common].drop(columns="t0"), trunc.loc[common].drop(columns="t0")
    for col in a.columns:
        if a[col].dtype.kind in "fi":
            assert np.allclose(a[col].astype(float), b[col].astype(float)), f"leak in {col}"
        else:
            assert (a[col].astype(str) == b[col].astype(str)).all(), f"leak in {col}"


if __name__ == "__main__":
    test_no_future_information()
    print("leakage test passed")
