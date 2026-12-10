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
                          oracle="DecodeTimedOracle", min_gap=1e-9,
                          min_rel_gap=0.0) -> pd.DataFrame:
    """
    For each policy and condition: what share of the oracle's improvement over
    the baseline it achieves.

        share_of_oracle_gain = (baseline - policy) / (baseline - oracle)

    E.g. pull 100 s, oracle 60 s, predicted 80 s: predicted gets 20 of the
    possible 40 s, a share of 0.5.

    1 means as good as the oracle, 0 means no better than the baseline,
    negative means worse than the baseline. NaN where the oracle did not beat
    the baseline by more than min_gap seconds, or by more than min_rel_gap as a
    fraction of the baseline: with a tiny gain the share is a ratio of noise.
    """
    ref = df[df["policy"].isin([baseline, oracle])].pivot_table(
        index=CONDITION, columns="policy", values=metric)
    gap = (ref[baseline] - ref[oracle]).rename("gap")
    out = df.join(ref[baseline].rename("baseline"), on=CONDITION).join(gap, on=CONDITION)
    out["share_of_oracle_gain"] = (out["baseline"] - out[metric]) / out["gap"]
    threshold = (min_rel_gap * out["baseline"]).clip(lower=min_gap)
    out.loc[out["gap"] <= threshold, "share_of_oracle_gain"] = float("nan")
    return out.drop(columns=["baseline", "gap"])


def wait_breakdown(df) -> pd.DataFrame:
    """
    Long table of time spent waiting, one row per run and reason, with readable
    reason names. Reasons missing from the summary are skipped. If the summary
    has requests_arrived, adds seconds_per_request (average wait per request).
    """
    present = [c for c in WAIT_REASONS if c in df.columns]
    ids = CONDITION + ["policy"] + (["requests_arrived"] if "requests_arrived" in df else [])
    long = df.melt(id_vars=ids, value_vars=present,
                   var_name="reason", value_name="request_seconds")
    long["reason"] = long["reason"].map(WAIT_REASONS)
    if "requests_arrived" in long:
        long["seconds_per_request"] = long["request_seconds"] / long["requests_arrived"]
        long = long.drop(columns="requests_arrived")
    return long


# --- figures ----------------------------------------------------------------

# Fixed policy order and display names: baselines, decode-timed, network rules.
POLICY_LABELS = {
    "DirectPush": "Direct push",
    "BufferedPull": "Buffered pull",
    "EagerStaged": "Eager staged",
    "ProgressivePrefill": "Progressive prefill (4 groups)",
    "DecodeTimedOracle": "Decode-timed (oracle)",
    "DecodeTimedPredicted@0": "Decode-timed (predicted, margin 0)",
    "DecodeTimedPredicted@0.5": "Decode-timed (predicted, margin 0.5)",
    "DecodeTimedPredicted@1": "Decode-timed (predicted, margin 1)",
    "BufferedPull+fifo": "Pull + FIFO network",
    "BufferedPullSmallestFirst": "Pull + smallest-first network",
    "BufferedPullSmallestFirstAged@20": "Smallest-first, 20 s guard",
    "BufferedPullSmallestFirstAged@40": "Smallest-first, 40 s guard",
    "BufferedPullSmallestFirstAged@80": "Smallest-first, 80 s guard",
    "BufferedPullSmallestFirstAged@160": "Smallest-first, 160 s guard",
    "AdmissionPullOracle": "Admission pull (oracle)",
    "AdmissionPullPredicted": "Admission pull (predicted)",
}

# Muted report palette, light mode
INK, INK_SECONDARY, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
PALETTE = ["#3963a1", "#33a6a0", "#853e69", "#739346", "#8b6fba", "#caaf59"]
BAR_COLOR = PALETTE[0]

# One fixed color per wait reason, in WAIT_REASONS order.
REASON_COLORS = dict(zip(WAIT_REASONS.values(), PALETTE))

METRIC_TITLES = {
    "first_decode_token_p50_s": "Median time to first decode token",
    "first_decode_token_p99_s": "P99 time to first decode token",
}


def policy_order(policies):
    """Known policies in POLICY_LABELS order, then any others alphabetically."""
    known = [p for p in POLICY_LABELS if p in set(policies)]
    return known + sorted(set(policies) - set(known))


# Paper layout: full text width of a two-column paper, 8 pt text to sit
# comfortably next to 10 pt body text. Titles and notes belong in the LaTeX
# caption, so figures carry only panel labels, axes, and a legend.
FIG_WIDTH = 7.0


def paper_style():
    """Matplotlib settings shared by every figure (Times-style serif text)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneric", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.titlepad": 5,
        "axes.labelsize": 8,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "text.color": INK,
        "figure.facecolor": SURFACE,
    })
    return plt


def top_legend(fig, axes, handles, top=0.94, ncol=None):
    """Legend above the first panel, left-aligned with the plot area."""
    fig.tight_layout(rect=(0, 0, 1, top))
    x0 = axes[0][0].get_position().x0
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(x0, top),
               ncol=ncol or len(handles), handlelength=1.6, columnspacing=1.4,
               borderaxespad=0, labelcolor=INK)


def save(fig, out_path):
    """Write the figure as a 300 dpi PNG and close it."""
    import matplotlib.pyplot as plt
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def style_axes(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def condition_label(budget, rate):
    return f"{budget:g} GiB, {LOAD_LEVELS.get(rate, f'{rate:g}x')}"


def plot_latency(df, out_path, metric="first_decode_token_p50_s", baseline="BufferedPull"):
    """
    Small multiples of one latency metric: rows are GPU KV budgets, columns are
    load levels, one bar per policy, and a dashed line at the baseline's value.
    Panels have independent x scales (latency spans orders of magnitude);
    say so in the caption.
    """
    plt = paper_style()
    from matplotlib.lines import Line2D

    budgets = sorted(df["gpu_budget_gib"].unique(), reverse=True)
    rates = sorted(df["arrival_multiplier"].unique())
    policies = policy_order(df["policy"])
    y = list(range(len(policies)))

    fig, axes = plt.subplots(len(budgets), len(rates), squeeze=False, sharey=True,
                             figsize=(FIG_WIDTH, 0.17 * len(policies) * len(budgets) + 0.9))
    for i, budget in enumerate(budgets):
        for j, rate in enumerate(rates):
            ax = axes[i][j]
            cell = df[(df["gpu_budget_gib"] == budget) & (df["arrival_multiplier"] == rate)]
            cell = cell.set_index("policy").reindex(policies)
            ax.barh(y, cell[metric], height=0.6, color=BAR_COLOR, zorder=2)
            if baseline in cell.index and pd.notna(cell.loc[baseline, metric]):
                ax.axvline(cell.loc[baseline, metric], color=INK_SECONDARY,
                           linestyle=(0, (3, 2)), linewidth=0.8, zorder=3)
            ax.set_title(condition_label(budget, rate))
            style_axes(ax)
            ax.set_xlim(left=0)
            if i == len(budgets) - 1:
                ax.set_xlabel("seconds")
        axes[i][0].set_yticks(y, [POLICY_LABELS.get(p, p) for p in policies], color=INK)
    axes[0][0].invert_yaxis()  # shared y: flip once so the first policy is on top

    top_legend(fig, axes, [Line2D([], [], color=INK_SECONDARY, linestyle=(0, (3, 2)),
                                  linewidth=0.8, label=f"{POLICY_LABELS.get(baseline, baseline)}")],
               top=0.95)
    return save(fig, out_path)


def plot_waits(df, out_path):
    """
    Small multiples of where requests waited: rows are GPU KV budgets, columns
    are load levels, one stacked bar per policy split by wait reason (average
    seconds per request). Independent x scales; say so in the caption.
    """
    plt = paper_style()
    from matplotlib.patches import Patch

    long = wait_breakdown(df)
    value = "seconds_per_request" if "seconds_per_request" in long else "request_seconds"
    budgets = sorted(df["gpu_budget_gib"].unique(), reverse=True)
    rates = sorted(df["arrival_multiplier"].unique())
    policies = policy_order(df["policy"])
    reasons = [r for r in WAIT_REASONS.values() if r in set(long["reason"])]
    y = list(range(len(policies)))

    fig, axes = plt.subplots(len(budgets), len(rates), squeeze=False, sharey=True,
                             figsize=(FIG_WIDTH, 0.17 * len(policies) * len(budgets) + 1.0))
    for i, budget in enumerate(budgets):
        for j, rate in enumerate(rates):
            ax = axes[i][j]
            cell = long[(long["gpu_budget_gib"] == budget) & (long["arrival_multiplier"] == rate)]
            table = cell.pivot_table(index="policy", columns="reason", values=value,
                                     aggfunc="sum").reindex(index=policies, columns=reasons)
            left = pd.Series(0.0, index=policies)
            for reason in reasons:
                widths = table[reason].fillna(0)
                ax.barh(y, widths, left=left, height=0.6, color=REASON_COLORS[reason],
                        edgecolor=SURFACE, linewidth=0.5, zorder=2)
                left += widths
            ax.set_title(condition_label(budget, rate))
            style_axes(ax)
            ax.set_xlim(left=0)
            if i == len(budgets) - 1:
                ax.set_xlabel("seconds per request" if value == "seconds_per_request"
                              else "request-seconds")
        axes[i][0].set_yticks(y, [POLICY_LABELS.get(p, p) for p in policies], color=INK)
    axes[0][0].invert_yaxis()

    top_legend(fig, axes, [Patch(color=REASON_COLORS[r], label=r) for r in reasons],
               top=0.92, ncol=3)
    return save(fig, out_path)


def place_end_labels(ax, ends, min_gap=0.07):
    """
    Label line ends without overlap: ends are (y, x, text). Labels keep their
    order and are pushed apart vertically to at least min_gap of the y range.
    """
    if not ends:
        return
    low, high = ax.get_ylim()
    gap = min_gap * (high - low)
    ends = sorted(ends)
    ys = [y for y, _, _ in ends]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + gap)
    for (y, x, text), label_y in zip(ends, ys):
        ax.annotate(text, (x, y), xytext=(x + 0.05, label_y), textcoords="data",
                    va="center", fontsize=7.5, color=INK)


def plot_predictor(df, out_path, prefix="DecodeTimedPredicted@", min_rel_gap=0.05):
    """
    Share of the oracle's gain over buffered pull that the predicted policy gets,
    against its safety margin. Rows: median and P99. Columns: GPU KV budgets.
    One line per load level. Conditions where the oracle beat pull by less than
    min_rel_gap (default 5%) of pull's value are left out and named in the panel
    label: with a gain that small, the share divides by differences comparable
    to the queue-reordering wobble between policies and swings wildly.
    """
    plt = paper_style()
    from matplotlib.lines import Line2D

    metrics = [m for m in METRIC_TITLES if m in df]
    budgets = sorted(df["gpu_budget_gib"].unique(), reverse=True)
    rates = sorted(df["arrival_multiplier"].unique())
    colors = dict(zip(rates, PALETTE))
    drawn = set()  # load levels that appear in at least one panel

    fig, axes = plt.subplots(len(metrics), len(budgets), squeeze=False, sharex=True,
                             figsize=(FIG_WIDTH, 2.1 * len(metrics) + 0.6))
    for i, metric in enumerate(metrics):
        share = share_of_oracle_gain(df, metric=metric, min_rel_gap=min_rel_gap)
        share = share[share["policy"].str.startswith(prefix)].copy()
        share["margin"] = share["policy"].str[len(prefix):].str.split("+").str[0].astype(float)
        for j, budget in enumerate(budgets):
            ax = axes[i][j]
            ax.axhline(0, color=INK_SECONDARY, linewidth=0.8, zorder=1)
            ax.axhline(1, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
            skipped, ends = [], []
            for rate in rates:
                line = share[(share["gpu_budget_gib"] == budget)
                             & (share["arrival_multiplier"] == rate)].sort_values("margin")
                line = line.dropna(subset=["share_of_oracle_gain"])
                load = LOAD_LEVELS.get(rate, f"{rate:g}x")
                if line.empty:
                    skipped.append(load)
                    continue
                drawn.add(rate)
                ax.plot(line["margin"], line["share_of_oracle_gain"], color=colors[rate],
                        linewidth=1.5, solid_capstyle="round", zorder=2)
                ax.scatter(line["margin"], line["share_of_oracle_gain"], s=22, color=colors[rate],
                           edgecolor=SURFACE, linewidth=1, zorder=3)
                ends.append((line["share_of_oracle_gain"].iloc[-1], line["margin"].iloc[-1], load))
            place_end_labels(ax, ends)
            label = f"{METRIC_TITLES[metric].split(' time')[0]}, {budget:g} GiB"
            if skipped:
                label += f" (no oracle gain: {', '.join(skipped)})"
            ax.set_title(label)
            style_axes(ax, grid_axis="y")
            ax.set_xticks([0, 0.5, 1])
            ax.set_xlim(-0.1, 1.4)
            if i == len(metrics) - 1:
                ax.set_xlabel("safety margin (copy times)")
            if j == 0:
                ax.set_ylabel("share of oracle gain")

    handles = [Line2D([], [], color=colors[r], linewidth=1.5, marker="o", markersize=4.5,
                      markeredgecolor=SURFACE, label=LOAD_LEVELS.get(r, f"{r:g}x"))
               for r in rates if r in drawn]
    handles += [Line2D([], [], color=INK_SECONDARY, linewidth=0.8, label="buffered pull (0)"),
                Line2D([], [], color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)),
                       label="oracle (1)")]
    top_legend(fig, axes, handles, top=0.93)
    return save(fig, out_path)


NETWORK_RULES = ["BufferedPull+fifo", "BufferedPullSmallestFirst",
                 "AdmissionPullOracle", "AdmissionPullPredicted"]


def plot_network(df, out_path, baseline="BufferedPull", rules=NETWORK_RULES, clip=50):
    """
    Network rules compared with buffered pull under equal bandwidth sharing
    (same copy rule, so only the network differs), as two labeled tables:
    median and P99. Rows are rules; columns are budget x load. Each cell prints
    the percent change in latency vs the baseline. Cell color is a diverging
    scale (blue = faster, plum = slower, light gray = about the same),
    saturating at +/-clip percent; explain it in the caption.
    """
    plt = paper_style()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    metrics = [m for m in METRIC_TITLES if m in df]
    budgets = sorted(df["gpu_budget_gib"].unique(), reverse=True)
    rates = sorted(df["arrival_multiplier"].unique())
    rules = [r for r in rules if r in set(df["policy"])]
    columns = [(b, r) for b in budgets for r in rates]
    cmap = LinearSegmentedColormap.from_list("faster_slower", [PALETTE[0], "#f0f0f0", PALETTE[2]])
    norm = TwoSlopeNorm(vmin=-clip, vcenter=0, vmax=clip)

    fig, axes = plt.subplots(len(metrics), 1, squeeze=False,
                             figsize=(FIG_WIDTH, (0.3 * len(rules) + 0.75) * len(metrics)))
    for i, metric in enumerate(metrics):
        ax = axes[i][0]
        change = change_vs_baseline(df, metric, baseline).set_index(
            ["policy", "gpu_budget_gib", "arrival_multiplier"])["pct_change"]
        grid = [[change.get((rule, b, r), float("nan")) for b, r in columns] for rule in rules]
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        for y, row in enumerate(grid):
            for x, value in enumerate(row):
                if pd.isna(value):
                    text, ink = "–", INK_SECONDARY
                else:
                    text = "0%" if round(value) == 0 else f"{value:+.0f}%".replace("-", "−")
                    ink = SURFACE if abs(value) > 0.6 * clip else INK
                ax.text(x, y, text, ha="center", va="center", fontsize=7.5, color=ink)
        ax.set_xticks([x - 0.5 for x in range(1, len(columns))], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(rules))], minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=1.5)
        for k in range(1, len(budgets)):
            ax.axvline(k * len(rates) - 0.5, color=SURFACE, linewidth=5)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(len(columns)),
                      [f"{b:g} GiB\n{LOAD_LEVELS.get(r, f'{r:g}x')}" for b, r in columns])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(rules)), [POLICY_LABELS.get(r, r) for r in rules], color=INK)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(METRIC_TITLES[metric].split(" time")[0], pad=24)
    fig.tight_layout()
    return save(fig, out_path)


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
    print(plot_waits(df, out / "waits.png"))
    if df["policy"].str.startswith("DecodeTimedPredicted@").any():
        print(plot_predictor(df, out / "predictor.png"))
    if df["policy"].isin(NETWORK_RULES).any():
        print(plot_network(df, out / "network.png"))


if __name__ == "__main__":
    main()
