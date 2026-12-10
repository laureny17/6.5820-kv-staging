import pandas as pd
import pytest

from tools.run_matrix import (
    build_run, main, parse_policy, scale_arrivals, simulator_end_time, summary_row,
    write_scaled_trace,
)


def trace():
    return pd.DataFrame({"request_id": [0, 1, 2],
                         "arrival_timestamp": [0.0, 0.0, 6.0],
                         "prompt_size": [100, 200, 300]})


def test_higher_multiplier_means_faster_arrivals():
    scaled = scale_arrivals(trace(), 2.0)
    assert scaled["arrival_timestamp"].tolist() == [0.0, 0.0, 3.0]
    assert scale_arrivals(trace(), 0.5)["arrival_timestamp"].tolist() == [0.0, 0.0, 12.0]


def test_everything_but_arrivals_is_unchanged():
    original = trace()
    scaled = scale_arrivals(original, 4.0)
    assert scaled["prompt_size"].tolist() == [100, 200, 300]
    assert original["arrival_timestamp"].tolist() == [0.0, 0.0, 6.0]  # input untouched


def test_rejects_nonpositive_multiplier():
    with pytest.raises(ValueError):
        scale_arrivals(trace(), 0)


def test_scaled_trace_written_once_per_multiplier(tmp_path):
    src = tmp_path / "trace.csv"
    trace().to_csv(src, index=False)
    path = write_scaled_trace(src, 0.6, tmp_path / "traces")
    assert path.name == "trace_0.6.csv"
    assert pd.read_csv(path)["arrival_timestamp"].tolist() == pytest.approx([0.0, 0.0, 10.0])
    assert write_scaled_trace(src, 0.6, tmp_path / "traces") == path


def test_policy_spec_can_set_predictor_margin():
    assert parse_policy("BufferedPull") == ("BufferedPull", {})
    assert parse_policy("DecodeTimedPredicted@0.5") == (
        "DecodeTimedPredicted", {"KV_STAGING_PREDICTOR_MARGIN": "0.5"})


def test_fifo_option_turns_off_network_sharing():
    assert parse_policy("BufferedPull+fifo") == (
        "BufferedPull", {"KV_STAGING_SHARE_NETWORK_BANDWIDTH": "false"})
    assert parse_policy("DecodeTimedPredicted@0.5+fifo") == (
        "DecodeTimedPredicted", {"KV_STAGING_PREDICTOR_MARGIN": "0.5",
                                 "KV_STAGING_SHARE_NETWORK_BANDWIDTH": "false"})


def test_unknown_option_is_rejected():
    with pytest.raises(ValueError, match="only \\+fifo"):
        parse_policy("BufferedPull+lifo")


def test_build_run_sets_budget_policy_and_paths(tmp_path):
    command, env, run_dir = build_run("t.csv", 40, 0.6, "DecodeTimedPredicted@1",
                                      slots=4, out_dir=tmp_path, overrides=["seed=1"])
    assert env == {"KV_STAGING_GPU_KV_BUDGET_GIB": "40",
                   "KV_STAGING_COPY_POLICY": "kvstage.policies.DecodeTimedPredicted",
                   "KV_STAGING_PREDICTOR_MARGIN": "1"}
    assert run_dir == tmp_path / "runs" / "40gib_0.6x_DecodeTimedPredicted@1"
    assert "trace.path=t.csv" in command
    assert "start_state.token.max_batch_size=4" in command
    assert f"output_dir={run_dir}" in command
    assert command[-1] == "seed=1"


def test_summary_row_flattens_wait_breakdown():
    metrics = {"requests_completed": 10, "copy_wait_request_seconds": {"no_pages": 2.5}}
    assert summary_row(160, 1.0, "BufferedPull", metrics, requests_in_trace=12) == {
        "gpu_budget_gib": 160, "arrival_multiplier": 1.0, "policy": "BufferedPull",
        "requests_in_trace": 12, "requests_completed": 10, "no_pages_request_seconds": 2.5}


def test_dry_run_prints_one_command_per_combination(tmp_path, capsys):
    src = tmp_path / "trace.csv"
    trace().to_csv(src, index=False)
    main(["--trace", str(src), "--policies", "BufferedPull", "EagerStaged",
          "--rates", "0.5", "1", "--budgets", "40", "--out", str(tmp_path), "--dry-run"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4                      # 2 policies x 2 rates x 1 budget
    assert not (tmp_path / "summary.csv").exists()


def test_end_time_from_config_or_override():
    assert simulator_end_time() == 86400
    assert simulator_end_time(["seed=1", "end_time=200000"]) == 200000


def test_skips_rates_that_would_run_past_end_time(tmp_path, capsys):
    src = tmp_path / "trace.csv"
    trace().to_csv(src, index=False)               # last arrival at 6 s
    # 1x ends at 6 s (fine); 0.00001x stretches it to 600,000 s, past 86,400 s.
    main(["--trace", str(src), "--policies", "BufferedPull", "--rates", "1", "0.00001",
          "--budgets", "40", "--out", str(tmp_path), "--dry-run"])
    out = capsys.readouterr()
    assert len(out.out.strip().splitlines()) == 1  # only the 1x run
    assert "SKIPPING  40 GiB, 1e-05x" in out.err


def test_summary_row_without_wait_breakdown():
    metrics = {"requests_completed": 10, "copy_wait_request_seconds": None}
    row = summary_row(160, 1.0, "ProgressivePrefill", metrics, requests_in_trace=10)
    assert row["requests_completed"] == 10
    assert not any(key.endswith("_request_seconds") for key in row)


def test_cpu_buffer_sets_env_and_run_dir(tmp_path):
    _, env, run_dir = build_run("t.csv", 160, 0.125, "BufferedPull", slots=4,
                                out_dir=tmp_path, cpu_buffer=32)
    assert env["KV_STAGING_CPU_BUFFER_GIB"] == "32"
    assert run_dir == tmp_path / "runs" / "32cpu_160gib_0.125x_BufferedPull"


def test_no_cpu_buffer_keeps_old_names(tmp_path):
    _, env, run_dir = build_run("t.csv", 160, 0.125, "BufferedPull", slots=4, out_dir=tmp_path)
    assert "KV_STAGING_CPU_BUFFER_GIB" not in env
    assert run_dir.name == "160gib_0.125x_BufferedPull"
    assert "cpu_buffer_gib" not in summary_row(160, 0.125, "BufferedPull", {})


def test_summary_row_records_cpu_buffer():
    row = summary_row(160, 0.125, "BufferedPull", {}, cpu_buffer=48)
    assert list(row)[:4] == ["gpu_budget_gib", "arrival_multiplier", "cpu_buffer_gib", "policy"]
    assert row["cpu_buffer_gib"] == 48


def test_dry_run_covers_every_cpu_buffer(tmp_path, capsys):
    src = tmp_path / "trace.csv"
    trace().to_csv(src, index=False)
    main(["--trace", str(src), "--policies", "BufferedPull", "EagerStaged", "--rates", "1",
          "--budgets", "160", "--cpu-buffers", "32", "64", "96", "--out", str(tmp_path), "--dry-run"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 6                      # 3 buffers x 2 policies
    assert sum("KV_STAGING_CPU_BUFFER_GIB=96" in line for line in lines) == 2


def test_network_bandwidth_sets_env_column_and_run_dir(tmp_path):
    _, env, run_dir = build_run("t.csv", 160, 0.125, "BufferedPull", slots=4, out_dir=tmp_path,
                                network_bandwidth=6.25)
    assert env["KV_STAGING_NETWORK_BANDWIDTH_GIBPS"] == "6.25"
    assert run_dir.name == "6.25net_160gib_0.125x_BufferedPull"
    assert summary_row(160, 0.125, "BufferedPull", {}, network_bandwidth=6.25)["network_gibps"] == 6.25


def test_dry_run_covers_buffers_times_bandwidths(tmp_path, capsys):
    src = tmp_path / "trace.csv"
    trace().to_csv(src, index=False)
    main(["--trace", str(src), "--policies", "BufferedPull", "--rates", "1", "--budgets", "160",
          "--cpu-buffers", "32", "64", "--network-bandwidths", "25", "4",
          "--out", str(tmp_path), "--dry-run"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4
    assert any("32cpu_4net_160gib_1x_BufferedPull" in line for line in lines)


def test_at_value_sets_age_limit_for_aged_smallest_first():
    assert parse_policy("BufferedPullSmallestFirstAged@20") == (
        "BufferedPullSmallestFirstAged", {"KV_STAGING_AGE_LIMIT_S": "20"})
