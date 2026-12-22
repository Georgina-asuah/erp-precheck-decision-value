"""SYNTHETIC purchase-to-pay log in the BPIC 2019 CSV schema.

FOR PIPELINE TESTING ONLY. Nothing generated here is evidence about any real
process; the runner stamps every table and figure produced from it.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

CATS = ["3-way match, invoice before GR", "3-way match, invoice after GR", "Consignment", "2-way match"]
CAT_P = [0.88, 0.06, 0.055, 0.005]
SPEND = ["Packaging", "Sales", "Logistics", "Labor", "Marketing", "CAPEX & SOCS", "Others"]


def generate(n_docs=12000, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vendors = [f"vendorID_{i:04d}" for i in range(600)]
    v_risk = rng.normal(-2.0, 0.9, len(vendors))
    users = [f"user_{i:03d}" for i in range(150)]
    u_risk = rng.normal(0, 0.4, len(users))
    start = pd.Timestamp("2018-01-01")
    rows = []
    case_no = 0
    for d in range(n_docs):
        t_doc = start + pd.Timedelta(minutes=int(rng.uniform(0, 365 * 24 * 60)))
        vi = int(rng.zipf(1.6) % len(vendors))
        ui = int(rng.integers(len(users)))
        cat = rng.choice(CATS, p=CAT_P)
        spend = rng.choice(SPEND)
        n_items = int(min(1 + rng.poisson(1.2), 12))
        for it in range(n_items):
            case_no += 1
            value = float(np.exp(rng.normal(6.5, 1.6)))
            month = (t_doc - start).days / 30
            drift = 0.6 if month > 7 and vi % 3 == 0 else 0.0  # vendor-specific shift mid-year
            logit = (v_risk[vi] + u_risk[ui] + 0.18 * (np.log(value) - 6.5) + 0.15 * (n_items - 2)
                     + (0.7 if cat == "3-way match, invoice before GR" else -0.4) + drift
                     + (0.3 if spend == "Packaging" else 0.0))
            y = rng.random() < 1 / (1 + np.exp(-logit))
            cid = f"{4507000000 + d}_{(it + 1) * 10:05d}"
            base = dict(case_spend=spend, company="companyID_0000", doctype="Standard PO",
                        sub=f"{spend} sub", doc=str(4507000000 + d), cat_name="Purchase order",
                        vendor=vendors[vi], itype="Standard", icat=cat, sclass="NPR", source="sourceSystemID_0000",
                        name=f"vendor {vi}", gr="False" if cat == "2-way match" else "True",
                        item=f"{(it + 1) * 10:05d}", case=cid,
                        goods="False" if cat == "2-way match" else "True")
            t = t_doc - pd.Timedelta(days=float(rng.exponential(3)))
            seq = []
            if rng.random() < 0.7:
                seq.append(("Create Purchase Requisition Item", t))
            t = t_doc + pd.Timedelta(minutes=it)
            seq.append(("Create Purchase Order Item", t))
            t2 = t + pd.Timedelta(days=float(rng.exponential(12)))
            if y:
                seq.append((rng.choice(["Change Price", "Change Quantity", "Remove Payment Block",
                                        "Cancel Invoice Receipt"]),
                            t + pd.Timedelta(days=float(rng.uniform(1, 60)))))
            if cat != "2-way match":
                seq.append(("Record Goods Receipt", t2))
            seq.append(("Vendor creates invoice", t2 + pd.Timedelta(days=float(rng.exponential(5)))))
            seq.append(("Record Invoice Receipt", t2 + pd.Timedelta(days=float(5 + rng.exponential(5)))))
            seq.append(("Clear Invoice", t2 + pd.Timedelta(days=float(30 + rng.exponential(20)))))
            for act, ts in seq:
                rows.append([len(rows), base["case_spend"], base["company"], base["doctype"], base["sub"],
                             base["doc"], base["cat_name"], base["vendor"], base["itype"], base["icat"],
                             base["sclass"], base["source"], base["name"], base["gr"], base["item"],
                             base["case"], base["goods"], users[ui], users[ui] if act != "Clear Invoice" else "batch_00",
                             act, round(value, 2), ts.strftime("%d-%m-%Y %H:%M:%S.000")])
    cols = ["eventID ", "case Spend area text", "case Company", "case Document Type",
            "case Sub spend area text", "case Purchasing Document", "case Purch. Doc. Category name",
            "case Vendor", "case Item Type", "case Item Category", "case Spend classification text",
            "case Source", "case Name", "case GR-Based Inv. Verif.", "case Item", "case concept:name",
            "case Goods Receipt", "event User", "event org:resource", "event concept:name",
            "event Cumulative net worth (EUR)", "event time:timestamp"]
    return pd.DataFrame(rows, columns=cols)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "SYNTHETIC_p2p_log.csv"
    df = generate()
    df.to_csv(out, index=False)
    print(out, len(df), "events", df["case concept:name"].nunique(), "cases")
