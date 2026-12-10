import math

import pandas as pd
import pytest

from tools.aggregate_repeated import ci95, condition_stats, main, paired_change


def summary():
    # Two workloads, one condition. The oracle is 10% faster than pull on
    # both, even though the workloads themselves differ a lot.
    rows = []
    for workload, base in (("seed_0", 20.0), ("seed_1", 30.0)):
        for policy, scale in (("BufferedPull", 1.0), ("DecodeTimedOracle", 0.9)):
            rows.append({"workload": workload, "gpu_budget_gib": 160, "arrival_multiplier": 0.125,
                         "policy": policy, "first_decode_token_p50_s": base * scale,
                         "first_decode_token_p99_s": base * scale * 4,
                         "staged_gpu_gb_seconds": 1000.0})
    return pd.DataFrame(rows)


def test_ci95_matches_t_interval():
    mean, half, n = ci95([1.0, 2.0, 3.0])
    assert (mean, n) == (2.0, 3)
    assert half == pytest.approx(4.302653 * 1.0 / math.sqrt(3))   # t(0.975, 2) * s / sqrt(n)


def test_ci95_single_value_and_empty():
    assert ci95([5.0])[0] == 5.0 and math.isnan(ci95([5.0])[1])
    assert ci95([])[2] == 0


def test_condition_stats_one_row_per_policy():
    table = condition_stats(summary())
    pull = table[table.policy == "BufferedPull"].iloc[0]
    assert pull.p50_mean == 25.0 and pull.n == 2
    assert pull.p50_ci > 0


def test_paired_change_removes_workload_variation():
    row = paired_change(summary(), "DecodeTimedOracle", "BufferedPull").iloc[0]
    assert row.p50_change_pct == pytest.approx(-10.0)
    assert row.p50_change_ci == pytest.approx(0.0)       # same -10% on both workloads
    assert row.staged_change_pct == pytest.approx(0.0)
    assert row.n == 2


def test_paired_change_skips_missing_workloads():
    df = summary()
    df = df[~((df.workload == "seed_1") & (df.policy == "DecodeTimedOracle"))]
    assert paired_change(df, "DecodeTimedOracle", "BufferedPull").iloc[0].n == 1


def test_main_writes_files_and_honors_exclude(tmp_path):
    df = pd.concat([summary(), summary().assign(workload="mooncake_conv_replay")])
    path = tmp_path / "summary.csv"
    df.to_csv(path, index=False)
    main([str(path), "--exclude", "mooncake_conv_replay",
          "--compare", "BufferedPull:DecodeTimedOracle"])
    stats = pd.read_csv(tmp_path / "stats.csv")
    paired = pd.read_csv(tmp_path / "paired.csv")
    assert set(stats.n) == {2}
    assert set(zip(paired.policy, paired.reference)) == {
        ("DecodeTimedOracle", "BufferedPull"), ("BufferedPull", "DecodeTimedOracle")}


def test_bad_compare_spec(tmp_path):
    path = tmp_path / "summary.csv"
    summary().to_csv(path, index=False)
    with pytest.raises(SystemExit):
        main([str(path), "--compare", "OnlyOne"])


def test_cpu_buffer_is_part_of_the_condition_when_present():
    small = summary().assign(cpu_buffer_gib=32)
    large = summary().assign(cpu_buffer_gib=96)
    # At 96 GiB the oracle is 20% faster instead of 10%.
    large.loc[large.policy == "DecodeTimedOracle", "first_decode_token_p50_s"] *= 0.8 / 0.9
    df = pd.concat([small, large], ignore_index=True)
    assert len(condition_stats(df)) == 4             # 2 buffers x 2 policies
    paired = paired_change(df, "DecodeTimedOracle", "BufferedPull").set_index("cpu_buffer_gib")
    assert paired.loc[32, "p50_change_pct"] == pytest.approx(-10.0)
    assert paired.loc[96, "p50_change_pct"] == pytest.approx(-20.0)
