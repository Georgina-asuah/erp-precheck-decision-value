"""Loading and normalising the BPI Challenge 2019 purchase-to-pay event log.

Accepts the official CSV (4TU.ResearchData, ``BPI_Challenge_2019.csv``) or the
XES export (``BPI_Challenge_2019.xes`` / ``.xes.gz``), optionally inside a .zip.
Column names differ between the two exports ("case Vendor" vs "case:Vendor"),
so every column is mapped onto one canonical schema.
"""
from __future__ import annotations

import hashlib
import tempfile
import io
import re
import zipfile
from pathlib import Path

import pandas as pd

# canonical name -> normalised source keys (lower case, prefixes stripped)
CANON = {
    "case": ["concept:name@case", "case concept:name", "case:concept:name"],
    "activity": ["concept:name@event", "event concept:name", "concept:name"],
    "ts": ["time:timestamp"],
    "resource": ["org:resource"],
    "user": ["user"],
    "value": ["cumulative net worth (eur)"],
    "spend_area": ["spend area text"],
    "sub_spend_area": ["sub spend area text"],
    "spend_class": ["spend classification text"],
    "company": ["company"],
    "doc_type": ["document type"],
    "doc_category": ["purch. doc. category name"],
    "purch_doc": ["purchasing document"],
    "vendor": ["vendor"],
    "vendor_name": ["name"],
    "item_type": ["item type"],
    "item_category": ["item category"],
    "item": ["item"],
    "source": ["source"],
    "gr_based_iv": ["gr-based inv. verif."],
    "goods_receipt": ["goods receipt"],
}


def _key(col: str) -> tuple[str, str]:
    """Return (scope, bare key) for a raw column name."""
    c = col.strip()
    scope = "event"
    for p in ("case:", "case "):
        if c.lower().startswith(p):
            return "case", c[len(p):].strip().lower()
    for p in ("event:", "event "):
        if c.lower().startswith(p):
            return "event", c[len(p):].strip().lower()
    return scope, c.lower()


def _rename(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for col in df.columns:
        scope, k = _key(col)
        if k == "concept:name":
            mapping[col] = "case" if scope == "case" else "activity"
            continue
        for canon, keys in CANON.items():
            if canon in ("case", "activity"):
                continue
            if k in keys and canon not in mapping.values():
                mapping[col] = canon
                break
    out = df.rename(columns=mapping)
    keep = [c for c in CANON if c in out.columns]
    missing = {"case", "activity", "ts"} - set(keep)
    if missing:
        raise ValueError(f"Required columns not found: {missing}. Columns seen: {list(df.columns)[:30]}")
    return out[keep]


def _read_raw(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            members = [m for m in z.namelist() if m.lower().endswith((".csv", ".xes", ".xes.gz"))]
            if not members:
                raise ValueError("zip contains no .csv/.xes file")
            m = sorted(members, key=lambda s: (not s.lower().endswith(".csv"), s))[0]
            tmp = Path(tempfile.gettempdir()) / Path(m).name
            tmp.write_bytes(z.read(m))
            return _read_raw(tmp)
    if name.endswith(".csv"):
        for enc in ("utf-8", "latin-1"):
            try:
                return pd.read_csv(path, encoding=enc, low_memory=False)
            except UnicodeDecodeError:
                continue
    if name.endswith((".xes", ".xes.gz")):
        # stream-convert (pm4py would need several GB of RAM for BPIC 2019)
        from .xes2csv import convert
        src = path
        if name.endswith(".gz"):
            import gzip, shutil
            src = Path(tempfile.gettempdir()) / path.name[:-3]
            with gzip.open(path) as fi, open(src, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        tmp = Path(path).with_name(Path(src).stem + "_from_xes.csv")   # cached next to the input
        if not tmp.exists() or tmp.stat().st_mtime < Path(src).stat().st_mtime:
            try:
                convert(str(src), str(tmp))
            except OSError:  # read-only input folder: cache in the temp directory instead
                tmp = Path(tempfile.gettempdir()) / tmp.name
                convert(str(src), str(tmp))
        return pd.read_csv(tmp, low_memory=False, dtype=str)
    raise ValueError(f"Unsupported file type: {path}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_log(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load the log and return (events, data-quality report)."""
    path = Path(path)
    raw = _read_raw(path)
    df = _rename(raw)
    q: dict = {"file": path.name, "sha256": file_sha256(path), "raw_events": int(len(df))}

    ts = pd.to_datetime(df["ts"], errors="coerce", utc=True)
    if ts.isna().mean() > 0.5:  # CSV export uses day-first strings
        ts = pd.to_datetime(df["ts"], errors="coerce", dayfirst=True, utc=True)
    df["ts"] = ts.dt.tz_localize(None)
    q["unparseable_ts"] = int(df["ts"].isna().sum())
    q["ts_min_raw"] = str(df["ts"].min())
    q["ts_max_raw"] = str(df["ts"].max())
    df = df.dropna(subset=["ts"])

    if "value" in df:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
    for c in df.columns:
        if c not in ("ts", "value"):
            df[c] = df[c].astype("string")
    df = df.sort_values(["case", "ts"], kind="mergesort").reset_index(drop=True)
    q["cases"] = int(df["case"].nunique())
    q["activities"] = df["activity"].value_counts().to_dict()
    q["synthetic"] = bool(re.search("synthetic", path.name, re.I))
    return df, q
