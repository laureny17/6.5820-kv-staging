"""
Column-width figures for the paper, drawn from the paired.csv files that
tools/aggregate_repeated.py writes (mean % change vs. a baseline, with a 95%
confidence interval across workloads).

    copy_col.png        median change vs. buffered pull for each copy policy,
                        at 160 and 40 GiB x three loads
    network_col.png     median and P99 change vs. equal sharing for each
                        network rule, at 160 GiB x three loads
    congestion_col.png  median and P99 change vs. equal sharing near
                        saturation, across network link speeds

Cells whose interval includes zero are grey. Usage (from the repo root):
    python -m tools.paper_figures --repeated results/repeated_runs/paired.csv \
        --congestion results/network_congestion/paired.csv --out results/paper_figures
"""

import argparse
from pathlib import Path

import pandas as pd

from tools.analyze_results import GRID, INK, INK_SECONDARY, PALETTE, paper_style, save, style_axes
from tools.plot_repeated import NEUTRAL, cell_color, cell_text

COLUMN_WIDTH = 3.35  # inches, one column of the two-column paper
LOADS = [(0.05, "light"), (0.125, "near\nsat."), (0.15, "over-\nloaded")]

COPY_ROWS = [("DirectPush", "Direct push"), ("EagerStaged", "Eager staging"),
             ("ProgressivePrefill", "Progressive prefill"),
             ("DecodeTimedOracle", "Decode-timed (oracle)"),
             ("DecodeTimedPredicted@1", "Decode-timed (predicted)")]
NETWORK_ROWS = [("BufferedPull+fifo", "FIFO"), ("BufferedPullSmallestFirst", "Smallest-first"),
                ("BufferedPullSmallestFirstAged@80", "Smallest-first + guard"),
                ("AdmissionPullOracle", "Admission (oracle)"),
                ("AdmissionPullPredicted", "Admission (predicted)")]
CONGESTION_LINES = [("BufferedPull+fifo", "FIFO"), ("BufferedPullSmallestFirst", "Smallest-first"),
                    ("BufferedPullSmallestFirstAged@80", "Smallest-first + 80 s guard")]


def lookup(paired, policy, budget, rate, short):
    row = paired[(paired.policy == policy) & (paired.gpu_budget_gib == budget)
                 & (paired.arrival_multiplier == rate)]
    if row.empty:
        return float("nan"), float("nan")
    return row[f"{short}_change_pct"].iloc[0], row[f"{short}_change_ci"].iloc[0]


def heatmap(groups, rows, out_path, row_label_width=1.25):
    """
    groups: [(group title, [(column label, cell getter)])], where a cell getter
    maps a policy to (change, ci). One block of columns per group.
    """
    plt = paper_style()
    ncols = sum(len(cols) for _, cols in groups)
    gap = 0.25
    width = ncols + gap * (len(groups) - 1)
    fig_w = COLUMN_WIDTH
    cell_w = (fig_w - row_label_width) / width
    fig_h = 0.62 + 0.3 * len(rows)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([row_label_width / fig_w, 0.02, 1 - row_label_width / fig_w - 0.01, 1 - 0.62 / fig_h])
    ax.set_xlim(0, width)
    ax.set_ylim(len(rows), 0)
    ax.axis("off")
    x = 0.0
    for title, cols in groups:
        ax.text(x + len(cols) / 2, -1.15, title, ha="center", va="bottom", fontsize=8, color=INK)
        for label, getter in cols:
            ax.text(x + 0.5, -0.12, label, ha="center", va="bottom", fontsize=6.5,
                    color=INK_SECONDARY, linespacing=0.95)
            for i, (policy, _) in enumerate(rows):
                change, ci = getter(policy)
                color = cell_color(change, ci)
                ax.add_patch(plt.Rectangle((x + 0.03, i + 0.05), 0.94, 0.9, color=color, linewidth=0))
                dark = color != NEUTRAL and sum(color) < 1.6
                if pd.isna(change):  # no data for this cell
                    ax.add_patch(plt.Rectangle((x + 0.03, i + 0.05), 0.94, 0.9, color=NEUTRAL, linewidth=0))
                    ax.text(x + 0.5, i + 0.5, "\u2013", ha="center", va="center", fontsize=7, color=INK_SECONDARY)
                    continue
                value, spread = cell_text(change, ci).split(" ± ")
                ink = "white" if dark else INK
                ax.text(x + 0.5, i + 0.42, value, ha="center", va="center", fontsize=7, color=ink)
                ax.text(x + 0.5, i + 0.78, f"±{spread}", ha="center", va="center", fontsize=5,
                        color=ink, alpha=0.85)
            x += 1
        x += gap
    for i, (_, label) in enumerate(rows):
        ax.text(-0.08, i + 0.5, label, ha="right", va="center", fontsize=7.5, color=INK)
    return save(fig, out_path)


def copy_figure(paired, out_path):
    p = paired[paired.reference == "BufferedPull"]
    groups = [(f"{budget} GiB", [(label, lambda pol, b=budget, r=rate: lookup(p, pol, b, r, "p50"))
                                 for rate, label in LOADS]) for budget in (160, 40)]
    return heatmap(groups, COPY_ROWS, out_path)


def network_figure(paired, out_path, budget=160):
    p = paired[paired.reference == "BufferedPull"]
    groups = [(title, [(label, lambda pol, r=rate, s=short: lookup(p, pol, budget, r, s))
                       for rate, label in LOADS])
              for short, title in (("p50", "Median TTFDT"), ("p99", "P99 TTFDT"))]
    return heatmap(groups, NETWORK_ROWS, out_path)


def congestion_figure(paired, out_path, rate=0.125, budget=160):
    plt = paper_style()
    from matplotlib.lines import Line2D
    p = paired[(paired.reference == "BufferedPull") & (paired.arrival_multiplier == rate)
               & (paired.gpu_budget_gib == budget)]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.75), sharex=True)
    colors = dict(zip([pol for pol, _ in CONGESTION_LINES], PALETTE))
    for ax, (short, title) in zip(axes, (("p50", "Median"), ("p99", "P99"))):
        for policy, _ in CONGESTION_LINES:
            line = p[p.policy == policy].sort_values("network_gibps")
            x, y, ci = line.network_gibps, line[f"{short}_change_pct"], line[f"{short}_change_ci"]
            ax.plot(x, y, color=colors[policy], marker="o", markersize=2.2, linewidth=1.0, zorder=3)
            ax.fill_between(x, y - ci, y + ci, color=colors[policy], alpha=0.15, linewidth=0, zorder=2)
        ax.axhline(0, color=INK_SECONDARY, linestyle=(0, (3, 2)), linewidth=0.7, zorder=1)
        style_axes(ax, grid_axis="y")
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(GRID)
        ax.set_xscale("log")
        ax.minorticks_off()
        ticks = sorted(p.network_gibps.unique())
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("link speed (GiB/s)", fontsize=7)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("% change vs. equal sharing", fontsize=7)
    handles = [Line2D([], [], color=colors[pol], marker="o", markersize=2.2, linewidth=1.0, label=label)
               for pol, label in CONGESTION_LINES]
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6.3, handlelength=1.4,
               columnspacing=0.9, bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    return save(fig, out_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--repeated", type=Path, default=Path("results/repeated_runs/paired.csv"))
    p.add_argument("--congestion", type=Path, default=Path("results/network_congestion/paired.csv"))
    p.add_argument("--out", type=Path, default=Path("results/paper_figures"))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    repeated = pd.read_csv(args.repeated)
    print(copy_figure(repeated, args.out / "copy_col.png"))
    print(network_figure(repeated, args.out / "network_col.png"))
    print(congestion_figure(pd.read_csv(args.congestion), args.out / "congestion_col.png"))


if __name__ == "__main__":
    main()
