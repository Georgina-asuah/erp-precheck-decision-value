"""Descriptive statistics for the data section (outcome profiling, lags, categories).

usage: python -m p2p.descriptives <log> <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .build import OUTCOMES, BuildConfig, build_cases
from .load import load_log
from .run import write_table


def main(log, out_dir):
    out = Path(out_dir)
    ev, q = load_log(log)
    t0 = ev[ev["activity"] == "Create Purchase Order Item"].groupby("case")["ts"].min()
    cat = ev.groupby("case")["item_category"].first()
    rows = []
    for a in ("Change Price", "Change Quantity", "Cancel Invoice Receipt", "Cancel Goods Receipt",
              "Set Payment Block", "Remove Payment Block", "Delete Purchase Order Item"):
        x = ev[ev["activity"] == a]
        lag = (x["ts"] - x["case"].map(t0)).dt.total_seconds() / 86400
        share = x.groupby("case").size().reindex(cat.index).fillna(0).gt(0).groupby(cat).mean()
        rows.append({"Activity": a, "Events": f"{len(x):,}",
                     "Median lag (days)": f"{lag.median():.1f}", "Within 90 days": f"{100 * (lag <= 90).mean():.0f}%",
                     "Share of items, 3-way before GR": f"{100 * share.get('3-way match, invoice before GR', np.nan):.1f}%",
                     "Share of items, 3-way after GR": f"{100 * share.get('3-way match, invoice after GR', np.nan):.1f}%",
                     "Role in this study": ("primary outcome" if a in OUTCOMES["correction"] else
                                            ("robustness outcome only" if a == "Remove Payment Block" else "excluded (cancellation)"))})
    write_table(pd.DataFrame(rows), out / "tables/tab_outcome_profile.tex",
                "Profile of candidate rework activities in the BPI Challenge 2019 log. Lag is measured from the "
                "creation of the purchase-order item; shares are the proportion of items in each item category with "
                "at least one such event.", "tab:outcome_profile", q["synthetic"], "lrrrrrl")
    cfg = BuildConfig()
    cases = build_cases(ev, cfg)
    m = cases["t0"].dt.to_period("M").astype(str)
    monthly = pd.DataFrame({"Decision month": sorted(m.unique())})
    g = cases.groupby(m)
    monthly["PO items"] = monthly["Decision month"].map(g.size()).map("{:,}".format)
    monthly["Rework rate"] = monthly["Decision month"].map(g["y"].mean()).map(lambda x: f"{100 * x:.1f}%")
    monthly["With requisition event"] = monthly["Decision month"].map(g["has_requisition"].mean()).map(lambda x: f"{100 * x:.1f}%")
    write_table(monthly, out / "tables/tab_monthly.tex",
                "Purchase-order items by decision month after censoring (90-day horizon), with their rework rate "
                "and the share whose prefix contains a purchase-requisition event. Note the break in September 2018.",
                "tab:monthly", q["synthetic"], "lrrr")
    print(pd.DataFrame(rows).to_string()); print(monthly.to_string()); print(cfg.report)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
