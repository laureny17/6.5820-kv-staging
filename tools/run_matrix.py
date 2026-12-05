"""
Run the simulator over a grid of policies, arrival-rate multipliers, and GPU
KV budgets, and collect every run's metrics into one summary CSV.
"""

from pathlib import Path

import pandas as pd


def scale_arrivals(trace: pd.DataFrame, multiplier: float) -> pd.DataFrame:
    """
    Return a copy of the trace with requests arriving `multiplier` times as
    fast: every arrival time is divided by it. Request order, sizes, and
    simultaneous arrivals are unchanged. Matches the arrival-rate pilot.
    """
    if multiplier <= 0:
        raise ValueError("arrival multiplier must be positive")
    scaled = trace.copy()
    scaled["arrival_timestamp"] = scaled["arrival_timestamp"] / multiplier
    return scaled


def write_scaled_trace(trace_path, multiplier, out_dir) -> Path:
    """Write the scaled trace once per multiplier and return its path."""
    out = Path(out_dir) / f"trace_{multiplier:g}.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        scale_arrivals(pd.read_csv(trace_path), multiplier).to_csv(out, index=False)
    return out
