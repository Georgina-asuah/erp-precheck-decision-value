"""Case-level dataset construction at a fixed decision point.

Decision point: the moment the purchase-order item is created (first
"Create Purchase Order Item" event). An intervention (e.g. a buyer pre-check of
price, quantity and vendor master data before the PO is released) can only use
information available at that moment.

Outcome: whether the case shows procurement rework within horizon H after the
decision point. Rework = price/quantity changes, payment-block handling, or
cancellation of goods/invoice receipts. Cases whose horizon is not fully
observed before the end of the log are dropped (right-censoring control).

Leakage control
---------------
* Only events with timestamp <= decision time enter case features.
* History features for the vendor and the PO creator count only items created
  and rework events recorded strictly before the decision time. Purchasing-
  document features use only sibling items created up to the decision time.
* tests/test_leakage.py verifies this by rebuilding all features from a log
  truncated at an arbitrary time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DECISION_ACTIVITY = "Create Purchase Order Item"

# Outcome definitions (chosen after profiling the BPIC 2019 log, see paper Sec. 4):
# * correction (primary): explicit corrections of order or matching documents.
# * price_qty: the narrowest definition, order-line corrections only.
# * broad: correction + "Remove Payment Block". Payment blocks are set
#   automatically at invoice posting (the setting is mostly not logged), and
#   their release is routine for invoices that arrive before goods receipt, so
#   this variant is a robustness check, not the primary outcome.
OUTCOMES = {
    "correction": ("Change Price", "Change Quantity", "Cancel Invoice Receipt",
                   "Cancel Goods Receipt", "Set Payment Block"),
    "price_qty": ("Change Price", "Change Quantity"),
    "broad": ("Change Price", "Change Quantity", "Cancel Invoice Receipt",
              "Cancel Goods Receipt", "Set Payment Block", "Remove Payment Block"),
}
REWORK_PRIMARY = OUTCOMES["correction"]
REWORK_PRICE_QTY = OUTCOMES["price_qty"]

CAT_COLS = [
    "item_category", "item_type", "doc_type", "doc_category", "spend_area",
    "sub_spend_area", "spend_class", "company", "source", "gr_based_iv", "goods_receipt",
]


@dataclass
class BuildConfig:
    horizon_days: int = 90
    window_start: str = "2018-01-01"   # decision times outside the documented
    window_end: str = "2019-01-31"     # 2018 PO window are treated as data-quality outliers
    rework: tuple = REWORK_PRIMARY
    prior_strength: float = 20.0       # Bayesian smoothing for history rates
    history: str = "exposure"          # "exposure" (v2, default), "cumulative" (v1) or "variant"
    # for history="variant" (ablation): which of the three v1 -> v2 changes to apply
    #   events:   "all" (v1: every correction event) | "horizon" (v2: lag in (0, H], items in the sample)
    #   rate:     "raw" (v1: earlier items in the denominator) | "maturity" (v2: lag-CDF exposure)
    #   activity: "cumulative" (v1: items since log start) | "window30" (v2: items in previous 30 days)
    history_parts: dict = field(default_factory=lambda: {"events": "horizon", "rate": "maturity",
                                                           "activity": "window30"})
    lag_ref_quantile: float = 0.40     # F estimated from items closed before this t0 quantile
    lag_ref_cut: str | None = None     # or an explicit date (overrides the quantile)
    report: dict = field(default_factory=dict)


def _history_cumulative(ev, cases, cfg):
    """v1 (pre-specified): cumulative counts and raw rates since the log start.

    Kept for transparency. On a left-truncated log both are non-stationary: counts
    grow with calendar time and rates are biased low early on, because recent
    items have not yet had time to show rework (see paper, Sec. 6.1).
    """
    rw_ev = ev[ev["activity"].isin(cfg.rework)][["case", "ts"]]
    k = cfg.prior_strength
    n_items_g = np.searchsorted(np.sort(cases["t0"].values), cases["t0"].values, side="left")
    n_rw_g = np.searchsorted(np.sort(rw_ev["ts"].values), cases["t0"].values, side="left")
    prior = np.where(n_items_g >= 200, n_rw_g / np.maximum(n_items_g, 1), 0.1)
    t0v = cases["t0"].values
    for obj in ("vendor", "creator"):
        if obj not in cases:
            continue
        key_of_case = cases[obj]
        rw_keys = rw_ev["case"].map(key_of_case)
        n_out, rate_out = np.zeros(len(cases)), prior.copy()
        rw_by_key = pd.Series(rw_ev["ts"].values).groupby(rw_keys.values).apply(lambda x: np.sort(x.values))
        for key, idx in pd.Series(np.arange(len(cases))).groupby(key_of_case.values).indices.items():
            t = t0v[idx]
            n_it = np.searchsorted(np.sort(t), t, side="left")
            n_rw = np.searchsorted(rw_by_key.get(key, np.array([], dtype=t.dtype)), t, side="left")
            n_out[idx] = n_it
            rate_out[idx] = (n_rw + k * prior[idx]) / (n_it + k)
        cases[f"{obj}_hist_n"] = np.log1p(n_out)
        cases[f"{obj}_hist_rate"] = rate_out


def _lag_cdf(rw_lag_days: np.ndarray, H: int) -> np.ndarray:
    """F[a] = share of within-horizon rework events with lag <= a days, a = 0..H."""
    lag = np.clip(np.ceil(rw_lag_days), 0, H).astype(int)
    hist = np.bincount(lag, minlength=H + 1)[: H + 1]
    return np.cumsum(hist) / max(hist.sum(), 1)


def _exposure_by_day(item_day: np.ndarray, query_day: np.ndarray, F: np.ndarray, D: int) -> np.ndarray:
    """Item-equivalents at risk at each query day: sum over items created on earlier
    days of F(min(age, H)), with F the rework-lag CDF. Same-day items are excluded."""
    H = len(F) - 1
    counts = np.bincount(item_day, minlength=D).astype(float)
    K = np.zeros(H)
    K[1:] = F[1:H]
    partial = np.convolve(counts, K)[:D]              # ages 1..H-1
    cum = np.concatenate([[0.0], np.cumsum(counts)])  # cum[d] = items on days < d
    full = cum[np.clip(query_day - H + 1, 0, D)]      # ages >= H count as 1
    return partial[query_day] + full


def _history_exposure(ev, cases, cfg):
    """v2 (revised): maturity-adjusted rework rates and windowed activity counts.

    rate = (rework events observed before t0 + k*prior) / (item-equivalents at risk + k),
    item-equivalents = sum over earlier items of F(min(age, H)), where F is the
    cumulative distribution of rework lags. F is estimated once, from items whose
    horizon closed within the first ``cfg.lag_ref_quantile`` of decision times,
    which is well before any deployment time used in the evaluation. This removes
    the immaturity bias of raw rates on a left-truncated log. Activity = items
    created in the previous 30 days.
    """
    H = int(cfg.horizon_days)
    Hd = np.timedelta64(H, "D")
    k = cfg.prior_strength
    t0_of = cases["t0"]
    rw_ev = ev[ev["activity"].isin(cfg.rework) & ev["case"].isin(t0_of.index)][["case", "ts"]].copy()
    rw_ev["lag"] = (rw_ev["ts"].values - t0_of.loc[rw_ev["case"]].values) / np.timedelta64(1, "D")
    rw_ev = rw_ev[(rw_ev["lag"] > 0) & (rw_ev["lag"] <= H)]
    # lag CDF from the earliest, fully observed items only
    ref_cut = pd.Timestamp(cfg.lag_ref_cut) if cfg.lag_ref_cut else t0_of.quantile(cfg.lag_ref_quantile)
    cfg.report["lag_cdf_ref_cut"] = str(ref_cut)
    ref_items = t0_of[t0_of + Hd <= ref_cut].index
    F = _lag_cdf(rw_ev.loc[rw_ev["case"].isin(ref_items), "lag"].values, H)
    cfg.report["lag_cdf_ref_items"] = int(len(ref_items))
    cfg.report["lag_cdf_F7_F30_F60"] = [float(F[7]), float(F[30]), float(F[60])]

    origin = t0_of.min().normalize()
    day = lambda x: ((pd.to_datetime(x) - origin) / pd.Timedelta(days=1)).astype(int)  # noqa: E731
    cday = np.asarray(day(cases["t0"].values))
    D = int(cday.max()) + 2
    t0v = cases["t0"].values
    rw_sorted = np.sort(rw_ev["ts"].values)
    n_rw_g = np.searchsorted(rw_sorted, t0v, side="left")
    expo_g = _exposure_by_day(cday, cday, F, D)
    prior = np.where(expo_g >= 200, n_rw_g / np.maximum(expo_g, 1e-9), 0.12)
    W = np.timedelta64(30, "D")
    for obj in ("vendor", "creator"):
        if obj not in cases:
            continue
        key_of_case = cases[obj]
        rw_keys = rw_ev["case"].map(key_of_case).values
        rw_groups = pd.Series(np.arange(len(rw_ev))).groupby(rw_keys).indices
        rw_ts = rw_ev["ts"].values
        rate_out, act_out = prior.copy(), np.zeros(len(cases))
        for key, idx in pd.Series(np.arange(len(cases))).groupby(key_of_case.values).indices.items():
            t = t0v[idx]
            rwt = np.sort(rw_ts[rw_groups[key]]) if key in rw_groups else np.array([], dtype=t.dtype)
            n_rw = np.searchsorted(rwt, t, side="left")
            expo = _exposure_by_day(cday[idx], cday[idx], F, D)
            rate_out[idx] = (n_rw + k * prior[idx]) / (expo + k)
            st = np.sort(t)
            act_out[idx] = np.searchsorted(st, t, side="left") - np.searchsorted(st, t - W, side="left")
        cases[f"{obj}_hist_rate"] = rate_out
        cases[f"{obj}_hist_n"] = np.log1p(act_out)   # items in previous 30 days


def _history_variant(ev, cases, cfg):
    """History features with each of the three v1 -> v2 changes switchable (ablation).

    events="all", rate="raw", activity="cumulative" reproduces v1 (_history_cumulative);
    events="horizon", rate="maturity", activity="window30" reproduces v2 (_history_exposure).
    The lag CDF F is always estimated from within-horizon lags of early, fully observed items.
    """
    parts = {"events": "horizon", "rate": "maturity", "activity": "window30", **cfg.history_parts}
    H = int(cfg.horizon_days)
    Hd = np.timedelta64(H, "D")
    k = cfg.prior_strength
    t0_of = cases["t0"]
    t0v = cases["t0"].values
    rw_all = ev[ev["activity"].isin(cfg.rework)][["case", "ts"]]
    rw_h = ev[ev["activity"].isin(cfg.rework) & ev["case"].isin(t0_of.index)][["case", "ts"]].copy()
    rw_h["lag"] = (rw_h["ts"].values - t0_of.loc[rw_h["case"]].values) / np.timedelta64(1, "D")
    rw_h = rw_h[(rw_h["lag"] > 0) & (rw_h["lag"] <= H)]
    rw_ev = rw_h if parts["events"] == "horizon" else rw_all

    if parts["rate"] == "maturity":
        ref_cut = pd.Timestamp(cfg.lag_ref_cut) if cfg.lag_ref_cut else t0_of.quantile(cfg.lag_ref_quantile)
        ref_items = t0_of[t0_of + Hd <= ref_cut].index
        F = _lag_cdf(rw_h.loc[rw_h["case"].isin(ref_items), "lag"].values, H)
        cfg.report["lag_cdf_F7_F30_F60"] = [float(F[7]), float(F[30]), float(F[60])]
        origin = t0_of.min().normalize()
        cday = np.asarray(((pd.to_datetime(t0v) - origin) / pd.Timedelta(days=1)).astype(int))
        D = int(cday.max()) + 2
        n_rw_g = np.searchsorted(np.sort(rw_ev["ts"].values), t0v, side="left")
        expo_g = _exposure_by_day(cday, cday, F, D)
        prior = np.where(expo_g >= 200, n_rw_g / np.maximum(expo_g, 1e-9), 0.12)
    else:
        n_items_g = np.searchsorted(np.sort(t0v), t0v, side="left")
        n_rw_g = np.searchsorted(np.sort(rw_ev["ts"].values), t0v, side="left")
        prior = np.where(n_items_g >= 200, n_rw_g / np.maximum(n_items_g, 1), 0.1)

    W = np.timedelta64(30, "D")
    for obj in ("vendor", "creator"):
        if obj not in cases:
            continue
        key_of_case = cases[obj]
        rw_keys = rw_ev["case"].map(key_of_case)
        ok = rw_keys.notna().values
        rw_groups = pd.Series(np.arange(int(ok.sum()))).groupby(rw_keys.values[ok]).indices
        rw_ts = rw_ev["ts"].values[ok]
        rate_out, act_out = prior.copy(), np.zeros(len(cases))
        for key, idx in pd.Series(np.arange(len(cases))).groupby(key_of_case.values).indices.items():
            t = t0v[idx]
            rwt = np.sort(rw_ts[rw_groups[key]]) if key in rw_groups else np.array([], dtype=t.dtype)
            n_rw = np.searchsorted(rwt, t, side="left")
            st = np.sort(t)
            n_it = np.searchsorted(st, t, side="left")
            if parts["rate"] == "maturity":
                denom = _exposure_by_day(cday[idx], cday[idx], F, D)
            else:
                denom = n_it
            rate_out[idx] = (n_rw + k * prior[idx]) / (denom + k)
            if parts["activity"] == "window30":
                act_out[idx] = n_it - np.searchsorted(st, t - W, side="left")
            else:
                act_out[idx] = n_it
        cases[f"{obj}_hist_rate"] = rate_out
        cases[f"{obj}_hist_n"] = np.log1p(act_out)


def build_cases(ev: pd.DataFrame, cfg: BuildConfig) -> pd.DataFrame:
    rep = cfg.report
    H = pd.Timedelta(days=cfg.horizon_days)
    # robust log end: BPIC 2019 contains a few far-future timestamps, so the
    # censoring horizon is anchored at the 99.9th percentile of event times
    log_end = ev["ts"].quantile(0.999)
    rep["log_end_used"] = str(log_end)
    rep["events_after_log_end"] = int((ev["ts"] > log_end).sum())

    dec = ev[ev["activity"] == DECISION_ACTIVITY].groupby("case", sort=False)["ts"].min().rename("t0")
    rep["cases_with_decision_event"] = int(len(dec))
    ev = ev.merge(dec, left_on="case", right_index=True, how="inner")

    in_win = (ev["t0"] >= pd.Timestamp(cfg.window_start)) & (ev["t0"] <= pd.Timestamp(cfg.window_end))
    rep["cases_outside_window_dropped"] = int(ev.loc[~in_win, "case"].nunique())
    ev = ev[in_win]

    pre = ev[ev["ts"] <= ev["t0"]]
    post = ev[(ev["ts"] > ev["t0"]) & (ev["ts"] <= ev["t0"] + H)]

    # ---- case attributes (static, known at creation) ----
    first = pre.groupby("case", sort=False).first()
    cases = pd.DataFrame(index=dec.index.intersection(first.index))
    cases["t0"] = dec.loc[cases.index]
    for c in CAT_COLS + ["vendor", "purch_doc", "resource", "user"]:
        if c in first.columns:
            cases[c] = first.loc[cases.index, c].astype("string").fillna("NA")
    # resource that created the PO item
    if "resource" in pre.columns:
        creator = pre[pre["activity"] == DECISION_ACTIVITY].groupby("case")["resource"].first()
        cases["creator"] = creator.reindex(cases.index).astype("string").fillna("NA")

    # ---- prefix (control-flow) features up to decision ----
    g = pre.groupby("case", sort=False)
    cases["n_prefix_events"] = g.size().reindex(cases.index).fillna(0)
    acts = pre["activity"]
    cases["has_requisition"] = pre[acts.str.contains("Requisition", na=False)].groupby("case").size().reindex(cases.index).fillna(0).gt(0).astype(int)
    cases["has_srm"] = pre[acts.str.startswith("SRM", na=False)].groupby("case").size().reindex(cases.index).fillna(0).gt(0).astype(int)
    # capped: a few events carry implausible timestamps (e.g. 1948)
    cases["prefix_span_days"] = ((g["ts"].max() - g["ts"].min()).dt.total_seconds() / 86400).reindex(cases.index).fillna(0).clip(0, 365)
    if "value" in pre.columns:
        v = pre[pre["activity"] == DECISION_ACTIVITY].groupby("case")["value"].first()
        cases["value"] = v.reindex(cases.index).fillna(0).clip(lower=0)
    else:
        cases["value"] = 0.0
    cases["log_value"] = np.log1p(cases["value"])
    cases["weekday"] = cases["t0"].dt.weekday
    cases["hour"] = cases["t0"].dt.hour

    # ---- object-context features (computed before censoring, on all cases) ----
    cases = cases.sort_values("t0", kind="mergesort")
    if cfg.history == "exposure":
        _history_exposure(ev, cases, cfg)
    elif cfg.history == "variant":
        _history_variant(ev, cases, cfg)
    else:
        _history_cumulative(ev, cases, cfg)
    if "purch_doc" in cases:
        # sibling items of the same purchasing document already created at t0
        cases["doc_items_at_t0"] = np.log1p(cases.groupby("purch_doc")["t0"].rank(method="max").values)
        cases["doc_value_at_t0"] = np.log1p(cases.groupby("purch_doc")["value"].cumsum().values)

    # ---- outcome ----
    rw = post[post["activity"].isin(cfg.rework)].groupby("case").size()
    cases["y"] = rw.reindex(cases.index).fillna(0).gt(0).astype(int)
    pq = post[post["activity"].isin(REWORK_PRICE_QTY)].groupby("case").size()
    cases["y_price_qty"] = pq.reindex(cases.index).fillna(0).gt(0).astype(int)

    # right-censoring: horizon must be fully observed
    observed = cases["t0"] + H <= log_end
    rep["cases_censored_dropped"] = int((~observed).sum())
    cases = cases[observed].copy()
    cases["r"] = cases["t0"] + H  # time at which the label becomes known (conservative)

    rep["cases_final"] = int(len(cases))
    rep["positive_rate"] = float(cases["y"].mean())
    rep["positive_rate_price_qty"] = float(cases["y_price_qty"].mean())
    return cases.reset_index(names="case_id")


FLAT_NUM = ["n_prefix_events", "has_requisition", "has_srm", "prefix_span_days", "log_value",
            "weekday", "hour"]
OBJ_NUM = ["vendor_hist_n", "vendor_hist_rate", "creator_hist_n", "creator_hist_rate",
           "doc_items_at_t0", "doc_value_at_t0"]


def feature_sets(cases: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    cats = [c for c in CAT_COLS if c in cases]
    flat = [c for c in FLAT_NUM if c in cases]
    obj = [c for c in OBJ_NUM if c in cases]
    return {"flat": (flat, cats), "object": (flat + obj, cats)}
