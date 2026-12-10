"""
Turn a run_repeated summary (one row per workload, condition, and policy)
into means with 95% confidence intervals, and paired comparisons between
policies.

Paired comparisons use the fact that every policy ran on the same workloads:
for each workload, compute policy A's percent change relative to policy B,
then report the mean change and its 95% confidence interval across
workloads. This is much tighter than comparing two separate intervals,
because workload-to-workload variation affects both policies alike.

Usage (from the repo root):
    python -m tools.aggregate_repeated .results/repeated/summary.csv \
        --exclude mooncake_conv_replay \
        --compare DecodeTimedOracle:ProgressivePrefill

Writes, next to the summary unless --out is given:
    stats.csv   mean, 95% CI half-width, and n for each metric
    paired.csv  every policy vs. --baseline, plus each --compare pair
Prints the near-saturation and overloaded rows of both.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = {"first_decode_token_p50_s": "p50", "first_decode_token_p99_s": "p99",
           "staged_gpu_gb_seconds": "staged"}
CONDITION = ["gpu_budget_gib", "arrival_multiplier"]
# Grid dimensions that only some summaries have (run_matrix --cpu-buffers, --network-bandwidths).
OPTIONAL_CONDITION = ["cpu_buffer_gib", "network_gibps"]


def condition_columns(df) -> list[str]:
    """The columns that identify a condition in this summary."""
    return CONDITION + [c for c in OPTIONAL_CONDITION if c in df.columns]


def ci95(values) -> tuple[float, float, int]:
    """(mean, 95% CI half-width from the t distribution, n). Half-width is NaN for n < 2."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n < 2:
        return float(x.mean()), float("nan"), 1
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(half), n


def condition_stats(df, metrics=METRICS) -> pd.DataFrame:
    """One row per condition and policy: <short>_mean, <short>_ci, and n for each metric."""
    rows = []
    cond = condition_columns(df)
    for key, group in df.groupby([*cond, "policy"], sort=True):
        row = dict(zip([*cond, "policy"], key))
        for column, short in metrics.items():
            mean, half, n = ci95(group[column])
            row.update({f"{short}_mean": mean, f"{short}_ci": half})
        row["n"] = n
        rows.append(row)
    return pd.DataFrame(rows)


def paired_change(df, policy, reference, metrics=METRICS) -> pd.DataFrame:
    """
    Percent change of `policy` relative to `reference`, paired by workload
    within each condition: 100 * (policy - reference) / reference, averaged
    over workloads with a 95% CI. Negative means `policy` is lower (faster,
    or less memory). Workloads missing either policy are left out.
    """
    rows = []
    cond = condition_columns(df)
    for key, group in df.groupby(cond, sort=True):
        a = group[group.policy == policy].set_index("workload")
        b = group[group.policy == reference].set_index("workload")
        shared = a.index.intersection(b.index)
        if shared.empty:
            continue
        row = dict(zip(cond, key)) | {"policy": policy, "reference": reference}
        for column, short in metrics.items():
            change = 100 * (a.loc[shared, column] - b.loc[shared, column]) / b.loc[shared, column]
            mean, half, n = ci95(change)
            row.update({f"{short}_change_pct": mean, f"{short}_change_ci": half})
        row["n"] = len(shared)
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", type=Path)
    p.add_argument("--exclude", nargs="*", default=[],
                   help="workloads to leave out of the intervals (e.g. the replay trace)")
    p.add_argument("--baseline", default="BufferedPull")
    p.add_argument("--compare", action="append", default=[], metavar="A:B",
                   help="extra paired comparison: percent change of A relative to B")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    df = pd.read_csv(args.summary)
    df = df[~df.workload.isin(args.exclude)]
    out = args.out or args.summary.parent
    out.mkdir(parents=True, exist_ok=True)

    table = condition_stats(df)
    pairs = [(policy, args.baseline) for policy in sorted(df.policy.unique()) if policy != args.baseline]
    for spec in args.compare:
        a, sep, b = spec.partition(":")
        if not sep or not a or not b:
            raise SystemExit(f"--compare expects A:B, got {spec!r}")
        pairs.append((a, b))
    paired = pd.concat([paired_change(df, a, b) for a, b in pairs], ignore_index=True)

    table.to_csv(out / "stats.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    print(f"wrote {out / 'stats.csv'} and {out / 'paired.csv'} "
          f"({df.workload.nunique()} workloads)", file=sys.stderr)
    cond = condition_columns(df)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        # Round only the measurements; the condition columns (e.g. 0.125) stay exact.
        print(table.round({c: 2 for c in table.columns if c not in cond}).to_string(index=False))
        print()
        print(paired.round({c: 1 for c in paired.columns if c not in cond}).to_string(index=False))


if __name__ == "__main__":
    main()
