import pandas as pd
import pytest

from tools.run_matrix import (
    build_run, main, parse_policy, scale_arrivals, summary_row, write_scaled_trace,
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
    assert summary_row(160, 1.0, "BufferedPull", metrics) == {
        "gpu_budget_gib": 160, "arrival_multiplier": 1.0, "policy": "BufferedPull",
        "requests_completed": 10, "no_pages_request_seconds": 2.5}


def test_dry_run_prints_one_command_per_combination(tmp_path, capsys):
    src = tmp_path / "trace.csv"
    trace().to_csv(src, index=False)
    main(["--trace", str(src), "--policies", "BufferedPull", "EagerStaged",
          "--rates", "0.5", "1", "--budgets", "40", "--out", str(tmp_path), "--dry-run"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4                      # 2 policies x 2 rates x 1 budget
    assert not (tmp_path / "summary.csv").exists()
