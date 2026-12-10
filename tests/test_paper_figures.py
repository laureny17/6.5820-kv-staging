import pandas as pd

from tools.paper_figures import CONGESTION_LINES, COPY_ROWS, NETWORK_ROWS, congestion_figure, copy_figure, network_figure


def paired(policies, budgets=(160, 40), rates=(0.05, 0.125, 0.15), **extra):
    rows = [dict(gpu_budget_gib=b, arrival_multiplier=r, policy=p, reference="BufferedPull",
                 p50_change_pct=-10.0, p50_change_ci=2.0, p99_change_pct=5.0, p99_change_ci=1.0, **extra)
            for b in budgets for r in rates for p in policies]
    return pd.DataFrame(rows)


def test_heatmaps_write_pngs(tmp_path):
    assert copy_figure(paired([p for p, _ in COPY_ROWS]), tmp_path / "c.png").stat().st_size > 0
    assert network_figure(paired([p for p, _ in NETWORK_ROWS]), tmp_path / "n.png").stat().st_size > 0


def test_missing_cells_do_not_crash(tmp_path):
    # Only one policy present; the rest are drawn as empty (NaN) cells.
    assert copy_figure(paired(["DirectPush"]), tmp_path / "c.png").exists()


def test_congestion_figure(tmp_path):
    frames = [paired([p for p, _ in CONGESTION_LINES], budgets=(160,), rates=(0.125,), network_gibps=bw)
              for bw in (4.0, 6.25, 12.5, 25.0)]
    assert congestion_figure(pd.concat(frames), tmp_path / "g.png").exists()
