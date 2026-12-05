import math

import pandas as pd
import pytest

from tools.analyze_results import (
    change_vs_baseline, load_summary, share_of_oracle_gain, wait_breakdown,
)


def summary():
    # Two conditions. In the first, pull 100 s, oracle 60 s, predicted 80 s.
    # In the second, the oracle doesn't beat pull at all.
    return pd.DataFrame({
        "gpu_budget_gib": [160] * 3 + [40] * 3,
        "arrival_multiplier": [0.125] * 3 + [0.05] * 3,
        "policy": ["BufferedPull", "DecodeTimedOracle", "DecodeTimedPredicted@0"] * 2,
        "first_decode_token_p50_s": [100.0, 60.0, 80.0, 50.0, 50.0, 55.0],
        "no_pages_request_seconds": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "pcie_busy_request_seconds": [0.5] * 6,
    })


def test_load_labels(tmp_path):
    path = tmp_path / "summary.csv"
    df = summary()
    df.loc[0, "arrival_multiplier"] = 0.3
    df.to_csv(path, index=False)
    loaded = load_summary(path)
    assert loaded["load"].tolist()[:2] == ["0.3x", "near saturation"]
    assert loaded["load"].iloc[3] == "light"


def test_change_vs_baseline():
    out = change_vs_baseline(summary(), "first_decode_token_p50_s")
    assert out["pct_change"].tolist() == pytest.approx([0, -40, -20, 0, 0, 10])


def test_share_of_oracle_gain():
    out = share_of_oracle_gain(summary())
    first = out[out["gpu_budget_gib"] == 160].set_index("policy")["share_of_oracle_gain"]
    assert first["DecodeTimedPredicted@0"] == pytest.approx(0.5)   # 20 of 40 s
    assert first["DecodeTimedOracle"] == pytest.approx(1.0)
    assert first["BufferedPull"] == pytest.approx(0.0)
    # No oracle gain in the second condition -> nothing to share.
    second = out[out["gpu_budget_gib"] == 40]["share_of_oracle_gain"]
    assert all(math.isnan(v) for v in second)


def test_wait_breakdown_is_long_with_readable_reasons():
    long = wait_breakdown(summary())
    assert len(long) == 6 * 2                     # 6 runs x 2 reasons present
    assert set(long["reason"]) == {"no free GPU pages", "PCIe busy"}
    row = long[(long["policy"] == "DecodeTimedOracle") & (long["gpu_budget_gib"] == 160)
               & (long["reason"] == "no free GPU pages")]
    assert row["request_seconds"].item() == 2.0


def test_policy_order_puts_known_policies_first():
    from tools.analyze_results import policy_order
    assert policy_order(["Zeta", "DecodeTimedOracle", "BufferedPull"]) == [
        "BufferedPull", "DecodeTimedOracle", "Zeta"]


def test_latency_figure_is_written(tmp_path):
    from tools.analyze_results import plot_latency
    out = plot_latency(summary(), tmp_path / "latency_p50.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_wait_breakdown_per_request_when_counts_known():
    df = summary().assign(requests_arrived=10)
    long = wait_breakdown(df)
    row = long[(long["policy"] == "BufferedPull") & (long["gpu_budget_gib"] == 160)
               & (long["reason"] == "no free GPU pages")]
    assert row["seconds_per_request"].item() == pytest.approx(0.1)   # 1 s over 10 requests


def test_waits_figure_is_written(tmp_path):
    from tools.analyze_results import plot_waits
    out = plot_waits(summary().assign(requests_arrived=10), tmp_path / "waits.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_tiny_oracle_gain_is_treated_as_no_gain():
    df = summary()
    df.loc[1, "first_decode_token_p50_s"] = 99.5        # oracle only 0.5% better than pull
    out = share_of_oracle_gain(df, min_rel_gap=0.01)
    assert out[out["gpu_budget_gib"] == 160]["share_of_oracle_gain"].isna().all()


def test_predictor_figure_is_written(tmp_path):
    from tools.analyze_results import plot_predictor
    out = plot_predictor(summary().assign(first_decode_token_p99_s=1.0), tmp_path / "predictor.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_network_figure_is_written(tmp_path):
    from tools.analyze_results import plot_network
    df = summary().assign(first_decode_token_p99_s=1.0)
    df.loc[2, "policy"] = "BufferedPullSmallestFirst"
    out = plot_network(df, tmp_path / "network.png")
    assert out.exists() and out.stat().st_size > 10_000
