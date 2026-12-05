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


# --- figures ----------------------------------------------------------------

# Fixed policy order and display names: baselines, decode-timed, network rules.
POLICY_LABELS = {
    "DirectPush": "Direct push",
    "BufferedPull": "Buffered pull",
    "EagerStaged": "Eager staged",
    "DecodeTimedOracle": "Decode-timed (oracle)",
    "DecodeTimedPredicted@0": "Decode-timed (predicted, margin 0)",
    "DecodeTimedPredicted@0.5": "Decode-timed (predicted, margin 0.5)",
    "DecodeTimedPredicted@1": "Decode-timed (predicted, margin 1)",
    "BufferedPull+fifo": "Pull + FIFO network",
    "BufferedPullSmallestFirst": "Pull + smallest-first network",
    "AdmissionPullOracle": "Admission pull (oracle)",
    "AdmissionPullPredicted": "Admission pull (predicted)",
}

# Reference palette, light mode (single series, so no categorical set needed).
INK, INK_SECONDARY, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BAR_COLOR = "#257de0"

METRIC_TITLES = {
    "first_decode_token_p50_s": "Median time to first decode token",
    "first_decode_token_p99_s": "P99 time to first decode token",
}


def policy_order(policies):
    """Known policies in POLICY_LABELS order, then any others alphabetically."""
    known = [p for p in POLICY_LABELS if p in set(policies)]
    return known + sorted(set(policies) - set(known))


def plot_latency(df, out_path, metric="first_decode_token_p50_s", baseline="BufferedPull"):
    """
    Small multiples of one latency metric: rows are GPU KV budgets, columns are
    load levels, one bar per policy, and a dashed line at the baseline's value.
    Panels have independent x scales because latency spans orders of magnitude.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = sorted(df["gpu_budget_gib"].unique(), reverse=True)
    rates = sorted(df["arrival_multiplier"].unique())
    policies = policy_order(df["policy"])
    labels = [POLICY_LABELS.get(p, p) for p in policies]
    y = list(range(len(policies)))

    fig, axes = plt.subplots(len(budgets), len(rates), squeeze=False, sharey=True,
                             figsize=(3.4 * len(rates) + 2.4,
                                      0.28 * len(policies) * len(budgets) + 1.4))
    fig.patch.set_facecolor(SURFACE)
    for i, budget in enumerate(budgets):
        for j, rate in enumerate(rates):
            ax = axes[i][j]
            cell = df[(df["gpu_budget_gib"] == budget) & (df["arrival_multiplier"] == rate)]
            cell = cell.set_index("policy").reindex(policies)
            ax.barh(y, cell[metric], height=0.55, color=BAR_COLOR, zorder=2)
            if baseline in cell.index and pd.notna(cell.loc[baseline, metric]):
                ax.axvline(cell.loc[baseline, metric], color=INK_SECONDARY,
                           linestyle=(0, (3, 3)), linewidth=1, zorder=3)
            load = LOAD_LEVELS.get(rate, f"{rate:g}x")
            ax.set_title(f"{budget:g} GiB · {load} ({rate:g}×)", fontsize=9, color=INK, loc="left")
            ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
            ax.set_xlim(left=0)
            if i == len(budgets) - 1:
                ax.set_xlabel("seconds", fontsize=8, color=INK_SECONDARY)
        axes[i][0].set_yticks(y, labels, fontsize=8, color=INK)
    axes[0][0].invert_yaxis()  # shared y: flip once so the first policy is on top

    title = METRIC_TITLES.get(metric, metric)
    fig.suptitle(f"{title}\ndashed line: {POLICY_LABELS.get(baseline, baseline)} · "
                 "x-axis scale differs per panel",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_path


def main(argv=None):
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description="Make report figures from a matrix runner summary.csv")
    p.add_argument("summary")
    p.add_argument("--out", default=None, help="figure folder (default: next to summary.csv)")
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.summary).parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    df = load_summary(args.summary)
    for metric, name in (("first_decode_token_p50_s", "latency_p50.png"),
                         ("first_decode_token_p99_s", "latency_p99.png")):
        print(plot_latency(df, out / name, metric=metric))


if __name__ == "__main__":
    main()
