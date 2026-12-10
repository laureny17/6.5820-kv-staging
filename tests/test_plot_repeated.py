import pandas as pd

from tools.plot_repeated import NEUTRAL, cell_color, cell_text, plot


def test_cell_text_uses_minus_sign_and_no_negative_zero():
    assert cell_text(-32.8, 6.0) == "−33% ± 6"
    assert cell_text(-0.3, 0.2) == "0% ± <1"
    assert cell_text(38.0, 3.5) == "+38% ± 4"


def test_grey_when_interval_includes_zero():
    assert cell_color(-1.5, 2.1) == NEUTRAL
    assert cell_color(-6.3, 1.6) != NEUTRAL
    assert cell_color(18.0, 2.0) != NEUTRAL


def test_plot_writes_png(tmp_path):
    rows = [dict(gpu_budget_gib=160.0, arrival_multiplier=r, policy=p, reference="BufferedPull",
                 p50_change_pct=-10.0, p50_change_ci=2.0, p99_change_pct=1.0, p99_change_ci=3.0)
            for r in (0.05, 0.125) for p in ("DirectPush", "DecodeTimedOracle")]
    out = plot(pd.DataFrame(rows), tmp_path / "fig.png")
    assert out.exists() and out.stat().st_size > 0


def test_plot_sweep_writes_png(tmp_path):
    from tools.plot_repeated import plot_sweep
    rows = [dict(gpu_budget_gib=160.0, arrival_multiplier=r, cpu_buffer_gib=b, policy=p,
                 reference="BufferedPull", p50_change_pct=-b / 4, p50_change_ci=2.0,
                 p99_change_pct=5.0, p99_change_ci=1.0)
            for r in (0.125, 0.15) for b in (32.0, 64.0) for p in ("EagerStaged", "AdmissionPullOracle")]
    out = plot_sweep(pd.DataFrame(rows), tmp_path / "sweep.png", "cpu_buffer_gib", "CPU buffer (GiB)")
    assert out.exists() and out.stat().st_size > 0


def test_plot_sweep_log_x(tmp_path):
    from tools.plot_repeated import plot_sweep
    rows = [dict(gpu_budget_gib=160.0, arrival_multiplier=0.125, network_gibps=b, policy="BufferedPull+fifo",
                 reference="BufferedPull", p50_change_pct=-10.0, p50_change_ci=2.0,
                 p99_change_pct=1.0, p99_change_ci=1.0) for b in (4.0, 6.25, 12.5, 25.0)]
    out = plot_sweep(pd.DataFrame(rows), tmp_path / "s.png", "network_gibps", "GiB/s", log_x=True)
    assert out.exists()
