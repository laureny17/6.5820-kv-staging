"""
Heatmap of each copy policy's change vs. buffered pull, averaged across
workloads, with the 95% confidence interval written in each cell.

Reads the paired.csv written by tools/aggregate_repeated.py. Same layout as
the single-run copy-policy heatmap: rows are policies, columns are
conditions, one panel each for median and P99. A cell is colored only when
its interval excludes zero; otherwise it is grey, meaning we can't tell the
policy apart from buffered pull.

Usage:
    python -m tools.plot_repeated .results/repeated/paired.csv --out fig.png
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tools.analyze_results import (CONDITION, FIG_WIDTH, GRID, INK, INK_SECONDARY, LOAD_LEVELS,
                                   PALETTE, POLICY_LABELS, paper_style, policy_order, save,
                                   style_axes, top_legend)

PANELS = [("p50", "Median"), ("p99", "P99")]
BETTER, WORSE, NEUTRAL = "#3963a1", "#853e69", "#efefef"


def cell_text(change, ci):
    pct = round(change)
    sign = "+" if pct > 0 else "\u2212" if pct < 0 else ""
    spread = f"{ci:.0f}" if round(ci) >= 1 else "<1"
    return f"{sign}{abs(pct)}% ± {spread}"


def cell_color(change, ci, scale=40.0):
    """Blue for a reliable improvement, mauve for a reliable slowdown, grey if the interval spans 0."""
    from matplotlib.colors import to_rgb
    if not np.isfinite(change) or abs(change) <= ci:
        return NEUTRAL
    strength = min(abs(change) / scale, 1.0) * 0.75 + 0.1
    base = np.array(to_rgb(BETTER if change < 0 else WORSE))
    return tuple(np.array(to_rgb(NEUTRAL)) * (1 - strength) + base * strength)


def plot(paired, out_path, reference="BufferedPull"):
    plt = paper_style()
    df = paired[paired["reference"] == reference]
    policies = policy_order(df["policy"])
    conditions = (df[CONDITION].drop_duplicates()
                  .sort_values(CONDITION, ascending=[False, True]).itertuples(index=False))
    conditions = [tuple(c) for c in conditions]

    fig, axes = plt.subplots(len(PANELS), 1, figsize=(FIG_WIDTH, 0.3 * len(policies) * len(PANELS) + 1.0))
    for ax, (short, title) in zip(axes, PANELS):
        ax.set_xlim(0, len(conditions))
        ax.set_ylim(len(policies), 0)
        for i, policy in enumerate(policies):
            for j, (budget, rate) in enumerate(conditions):
                row = df[(df.policy == policy) & (df.gpu_budget_gib == budget) & (df.arrival_multiplier == rate)]
                if row.empty:
                    continue
                change, ci = row[f"{short}_change_pct"].iloc[0], row[f"{short}_change_ci"].iloc[0]
                color = cell_color(change, ci)
                ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=color, linewidth=0))
                dark = color != NEUTRAL and sum(color) < 1.6
                ax.text(j + 0.5, i + 0.5, cell_text(change, ci), ha="center", va="center",
                        color="white" if dark else INK, fontsize=7.5)
        ax.set_yticks([i + 0.5 for i in range(len(policies))],
                      [POLICY_LABELS.get(p, p) for p in policies], color=INK)
        ax.set_xticks([j + 0.5 for j in range(len(conditions))],
                      [f"{b:g} GiB\n{LOAD_LEVELS.get(r, f'{r:g}x')}" for b, r in conditions],
                      color=INK_SECONDARY)
        ax.xaxis.tick_top()
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, pad=24)
    fig.tight_layout()
    return save(fig, out_path)


def plot_sweep(paired, out_path, dimension, xlabel, reference="BufferedPull", log_x=False):
    """
    Lines of each policy's change vs. `reference` across one swept setting
    (e.g. cpu_buffer_gib), with a shaded 95% interval. Rows: median, P99.
    Columns: one per (budget, load) condition.
    """
    plt = paper_style()
    from matplotlib.lines import Line2D
    df = paired[paired["reference"] == reference]
    policies = policy_order(df["policy"])
    colors = dict(zip(policies, PALETTE))
    conditions = sorted({tuple(c) for c in df[CONDITION].itertuples(index=False)},
                        key=lambda c: (-c[0], c[1]))
    fig, axes = plt.subplots(len(PANELS), len(conditions), squeeze=False, sharex=True,
                             figsize=(FIG_WIDTH, 4.2))
    for i, (short, title) in enumerate(PANELS):
        for j, (budget, rate) in enumerate(conditions):
            ax = axes[i][j]
            cell = df[(df.gpu_budget_gib == budget) & (df.arrival_multiplier == rate)]
            for policy in policies:
                line = cell[cell.policy == policy].sort_values(dimension)
                x, y = line[dimension], line[f"{short}_change_pct"]
                ci = line[f"{short}_change_ci"]
                ax.plot(x, y, color=colors[policy], marker="o", markersize=2.5, linewidth=1.1, zorder=3)
                ax.fill_between(x, y - ci, y + ci, color=colors[policy], alpha=0.15, linewidth=0, zorder=2)
            ax.axhline(0, color=INK_SECONDARY, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
            style_axes(ax, grid_axis="y")
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_color(GRID)
            ax.set_title(f"{title}, {budget:g} GiB {LOAD_LEVELS.get(rate, f'{rate:g}x')}")
            if log_x:
                ax.set_xscale("log")
                ax.minorticks_off()
            ticks = sorted(cell[dimension].unique())
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            if i == len(PANELS) - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(f"% change vs. {POLICY_LABELS.get(reference, reference).lower()}")
    handles = [Line2D([], [], color=colors[p], marker="o", markersize=2.5, linewidth=1.1,
                      label=POLICY_LABELS.get(p, p)) for p in policies]
    top_legend(fig, axes, handles, top=0.88, ncol=3)
    return save(fig, out_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("paired", type=Path, help="paired.csv from tools.aggregate_repeated")
    p.add_argument("--reference", default="BufferedPull")
    p.add_argument("--sweep", default=None, metavar="COLUMN",
                   help="draw lines across this swept column (e.g. cpu_buffer_gib) instead of a heatmap")
    p.add_argument("--xlabel", default=None, help="x-axis label for --sweep")
    p.add_argument("--log-x", action="store_true", help="log-scale x axis for --sweep")
    p.add_argument("--leave-out", nargs="*", default=[], metavar="POLICY",
                   help="policies to leave off the figure (e.g. one whose interval swamps the rest)")
    p.add_argument("--out", type=Path, default=None,
                   help="output PNG (default: copy_policies_ci.png next to paired.csv)")
    args = p.parse_args(argv)
    paired = pd.read_csv(args.paired)
    paired = paired[~paired.policy.isin(args.leave_out)]
    if args.sweep:
        out = args.out or args.paired.parent / f"{args.sweep}_sweep.png"
        print(plot_sweep(paired, out, args.sweep, args.xlabel or args.sweep,
                         reference=args.reference, log_x=args.log_x))
    else:
        out = args.out or args.paired.parent / "copy_policies_ci.png"
        print(plot(paired, out, reference=args.reference))


if __name__ == "__main__":
    main()
