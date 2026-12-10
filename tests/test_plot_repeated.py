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
