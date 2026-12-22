"""Memory-safe streaming conversion of a (large) XES file to a flat CSV.

pm4py loads the whole log into memory; the 728 MB BPIC 2019 XES needs far more RAM
than that. This converter streams traces with iterparse and writes one row per
event, with trace attributes prefixed "case:" (the same naming pm4py uses), so
the loader treats the CSV exactly like a pm4py export.

usage: python -m p2p.xes2csv <in.xes> <out.csv>
"""
from __future__ import annotations

import csv
import sys
import xml.etree.ElementTree as ET

ATTR_TAGS = {"string", "date", "int", "float", "boolean", "id"}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def convert(src: str, dst: str) -> tuple[int, int]:
    trace_keys: list[str] = []
    event_keys: list[str] = []
    rows_buffer = []
    n_traces = n_events = 0
    writer = None
    fh = open(dst, "w", newline="", encoding="utf-8")
    depth_stack: list[str] = []
    trace_attrs: dict = {}
    event_attrs: dict | None = None
    in_global = False
    global_scope = "event"

    for ev, el in ET.iterparse(src, events=("start", "end")):
        tag = _local(el.tag)
        if ev == "start":
            depth_stack.append(tag)
            if tag == "global":
                in_global = True
                global_scope = el.get("scope", "event")
            elif tag == "trace":
                trace_attrs = {}
            elif tag == "event":
                event_attrs = {}
            continue
        # end
        depth_stack.pop()
        if tag == "global":
            in_global = False
            el.clear()
            continue
        if in_global:
            if tag in ATTR_TAGS:  # schema declared in <global>: fixes the column set
                (trace_keys if global_scope == "trace" else event_keys).append(el.get("key"))
            continue
        if tag in ATTR_TAGS and depth_stack:
            parent = depth_stack[-1]
            key, val = el.get("key"), el.get("value")
            if parent == "event" and event_attrs is not None:
                event_attrs[key] = val
            elif parent == "trace":
                trace_attrs[key] = val
        elif tag == "event":
            rows_buffer.append(event_attrs)
            event_attrs = None
            el.clear()
        elif tag == "trace":
            for k in trace_attrs:
                if k not in trace_keys:
                    trace_keys.append(k)
            for e in rows_buffer:
                for k in e:
                    if k not in event_keys:
                        event_keys.append(k)
            if writer is None:
                header = [f"case:{k}" for k in trace_keys] + event_keys
                writer = csv.writer(fh)
                writer.writerow(header)
                fixed_trace, fixed_event = list(trace_keys), list(event_keys)
            for e in rows_buffer:
                extra = [k for k in e if k not in fixed_event]
                if extra:  # schema drift guard: never silently drop attributes
                    raise ValueError(f"event attribute(s) not in first trace: {extra}")
                writer.writerow([trace_attrs.get(k, "") for k in fixed_trace]
                                + [e.get(k, "") for k in fixed_event])
            n_traces += 1
            n_events += len(rows_buffer)
            rows_buffer = []
            el.clear()
    fh.close()
    return n_traces, n_events


if __name__ == "__main__":
    t, e = convert(sys.argv[1], sys.argv[2])
    print(f"{t} traces, {e} events -> {sys.argv[2]}")
