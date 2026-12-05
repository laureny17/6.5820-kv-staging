"""
Turn a matrix runner summary.csv into the comparisons the report needs.
Plotting lives in later functions; these are the calculations underneath.

Each row of summary.csv is one run: (gpu_budget_gib, arrival_multiplier,
policy) plus its metrics. A "condition" is one (budget, multiplier) pair;
policies are compared within a condition, since they saw identical requests.
"""

import pandas as pd

CONDITION = ["gpu_budget_gib", "arrival_multiplier"]

# Load levels chosen in results/arrival_rate_replay/README.md.
LOAD_LEVELS = {0.05: "light", 0.125: "near saturation", 0.15: "overloaded"}

# summary.csv column -> readable name, for the wait-time breakdown.
WAIT_REASONS = {
    "kv_not_ready_request_seconds": "KV not in CPU yet",
    "no_pages_request_seconds": "no free GPU pages",
    "no_slot_request_seconds": "no decode slot",
    "pcie_busy_request_seconds": "PCIe busy",
    "policy_wait_request_seconds": "policy chose to wait",
    "fifo_wait_request_seconds": "behind another request",
}


def load_summary(path, load_levels=LOAD_LEVELS) -> pd.DataFrame:
    """Read summary.csv and add a `load` label for each arrival multiplier."""
    df = pd.read_csv(path)
    df["load"] = df["arrival_multiplier"].map(load_levels).fillna(
        df["arrival_multiplier"].map(lambda m: f"{m:g}x"))
    return df


def change_vs_baseline(df, metric, baseline="BufferedPull") -> pd.DataFrame:
    """
    Percent change in `metric` relative to the baseline policy in the same
    condition. Negative means lower than the baseline (better, for latency).
    """
    base = df[df["policy"] == baseline].set_index(CONDITION)[metric].rename("baseline")
    out = df.join(base, on=CONDITION)
    out["pct_change"] = 100 * (out[metric] - out["baseline"]) / out["baseline"]
    return out.drop(columns="baseline")


def share_of_oracle_gain(df, metric="first_decode_token_p50_s", baseline="BufferedPull",
                          oracle="DecodeTimedOracle", min_gap=1e-9) -> pd.DataFrame:
    """
    For each policy and condition: what share of the oracle's improvement over
    the baseline it achieves.

        share_of_oracle_gain = (baseline - policy) / (baseline - oracle)

    E.g. pull 100 s, oracle 60 s, predicted 80 s: predicted gets 20 of the
    possible 40 s, a share of 0.5.

    1 means as good as the oracle, 0 means no better than the baseline,
    negative means worse than the baseline. NaN where the oracle did not beat
    the baseline (by more than min_gap), since there is no gain to share.
    """
    ref = df[df["policy"].isin([baseline, oracle])].pivot_table(
        index=CONDITION, columns="policy", values=metric)
    gap = (ref[baseline] - ref[oracle]).rename("gap")
    out = df.join(ref[baseline].rename("baseline"), on=CONDITION).join(gap, on=CONDITION)
    out["share_of_oracle_gain"] = (out["baseline"] - out[metric]) / out["gap"]
    out.loc[out["gap"] <= min_gap, "share_of_oracle_gain"] = float("nan")
    return out.drop(columns=["baseline", "gap"])


def wait_breakdown(df) -> pd.DataFrame:
    """
    Long table of request-seconds spent waiting, one row per run and reason,
    with readable reason names. Reasons missing from the summary are skipped.
    """
    present = [c for c in WAIT_REASONS if c in df.columns]
    long = df.melt(id_vars=CONDITION + ["policy"], value_vars=present,
                   var_name="reason", value_name="request_seconds")
    long["reason"] = long["reason"].map(WAIT_REASONS)
    return long
