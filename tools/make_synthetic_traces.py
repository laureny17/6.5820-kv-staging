"""
Make independent synthetic workloads from the replay trace, one per seed, so
every policy can be run on several workloads and reported with confidence
intervals instead of a single run.

Each synthetic trace keeps Mooncake's request sizes but draws new arrival
times:
    sizes     Requests are drawn from the replay trace with replacement. Each
              request keeps its (prompt length, output length) pair, so the
              joint size distribution is unchanged.
    arrivals  Poisson arrivals (exponential gaps) at the replay trace's mean
              arrival rate, so the matrix runner's rate multipliers keep the
              same meaning. Poisson arrivals are less bursty than the real
              trace, so recheck load levels before using these traces.

Usage (from the repo root):
    python -m tools.make_synthetic_traces --seeds 0 1 2 3 4

Writes traces/synthetic/seed_<k>.csv for each seed and
traces/synthetic/synthetic.json (source, rate, request count, seeds).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def mean_arrival_rate(trace: pd.DataFrame) -> float:
    """Requests per second over the trace's span: (n - 1) gaps in (last - first) seconds."""
    span = trace["arrival_timestamp"].max() - trace["arrival_timestamp"].min()
    if len(trace) < 2 or span <= 0:
        raise ValueError("need at least two requests spread over time to estimate a rate")
    return (len(trace) - 1) / span


def synthesize(source: pd.DataFrame, n: int, seed: int, rate: float | None = None) -> pd.DataFrame:
    """
    Return an n-request trace: rows of `source` drawn with replacement, with
    Poisson arrivals at `rate` (default: the source's mean rate), starting at
    t = 0. The same seed always gives the same trace.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    rate = mean_arrival_rate(source) if rate is None else rate
    if rate <= 0:
        raise ValueError("rate must be positive")
    rng = np.random.default_rng(seed)
    rows = source.iloc[rng.integers(0, len(source), size=n)].reset_index(drop=True)
    gaps = rng.exponential(1.0 / rate, size=n)
    gaps[0] = 0.0
    out = rows.copy()
    out["request_id"] = np.arange(n)
    out["arrival_timestamp"] = np.round(np.cumsum(gaps), 6)
    return out[source.columns]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=Path("traces/mooncake_conv_replay.csv"))
    p.add_argument("--n", type=int, default=4590, help="requests per trace")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out-dir", type=Path, default=Path("traces/synthetic"))
    args = p.parse_args(argv)

    source = pd.read_csv(args.source)
    rate = mean_arrival_rate(source)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        synthesize(source, args.n, seed, rate).to_csv(args.out_dir / f"seed_{seed}.csv", index=False)
    meta = {"source": str(args.source), "requests_per_trace": args.n,
            "arrival_rate_per_s": rate, "seeds": args.seeds}
    (args.out_dir / "synthetic.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
