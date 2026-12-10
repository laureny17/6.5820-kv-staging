"""
Who wins and who loses under a policy? Splits a run's requests into four
equal groups by KV cache size and reports each group's median and P99 time to
first decode token. With two runs on the same trace, also reports the change
from the first (the reference) to the second.

KV size comes from the net_start event (bytes sent over the link). Size
quartiles are computed from the reference run, so both runs use the same
groups of requests.

Usage:
    python -m tools.size_breakdown <reference>/staging_events_0.csv [<other>/staging_events_0.csv]
"""

import argparse
import csv

import numpy as np
import pandas as pd

GROUPS = ["smallest 25%", "25-50%", "50-75%", "largest 25%"]


def request_table(events) -> pd.DataFrame:
    """One row per completed request: kv_bytes and wait (first decode token - arrival)."""
    arrive, first, size = {}, {}, {}
    for e in events:
        rid, kind = int(e["request_id"]), e["event"]
        if rid < 0:
            continue
        if kind == "arrive":
            arrive[rid] = float(e["t"])
        elif kind == "first_decode_token":
            first[rid] = float(e["t"])
        elif kind == "net_start":
            size[rid] = int(float(e["bytes"]))
    rows = [{"request_id": r, "kv_bytes": size.get(r, np.nan), "wait_s": first[r] - arrive[r]}
            for r in first if r in arrive]
    return pd.DataFrame(rows).set_index("request_id")


def size_groups(table: pd.DataFrame) -> pd.Series:
    """Quartile label per request, by KV size."""
    return pd.qcut(table["kv_bytes"].rank(method="first"), 4, labels=GROUPS)


def breakdown(reference: pd.DataFrame, other: pd.DataFrame | None = None) -> pd.DataFrame:
    groups = size_groups(reference)
    out = pd.DataFrame({"median_kv_gib": reference.kv_bytes.groupby(groups, observed=True).median() / 1024**3})
    for name, table in (("ref", reference), ("other", other)):
        if table is None:
            continue
        waits = table["wait_s"].reindex(groups.index).groupby(groups, observed=True)
        out[f"{name}_p50_s"] = waits.median()
        out[f"{name}_p99_s"] = waits.quantile(0.99)
    out.index.name = "KV size group"
    if other is not None:
        for q in ("p50", "p99"):
            out[f"{q}_change_pct"] = 100 * (out[f"other_{q}_s"] - out[f"ref_{q}_s"]) / out[f"ref_{q}_s"]
    return out


def read(path) -> pd.DataFrame:
    with open(path, newline="") as f:
        return request_table(csv.DictReader(f))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("reference")
    p.add_argument("other", nargs="?")
    args = p.parse_args(argv)
    table = breakdown(read(args.reference), read(args.other) if args.other else None)
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
