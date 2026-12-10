import sys

import pandas as pd
import pytest

from tools.run_repeated import combine, main, matrix_command, workload_name


def test_workload_is_trace_name_without_extension():
    assert workload_name("traces/synthetic/seed_3.csv") == "seed_3"


def test_matrix_command_passes_args_through(tmp_path):
    command = matrix_command("traces/synthetic/seed_0.csv", tmp_path, ["--rates", "0.125"])
    assert command[:3] == [sys.executable, "-m", "tools.run_matrix"]
    assert command[command.index("--trace") + 1] == "traces/synthetic/seed_0.csv"
    assert command[command.index("--out") + 1] == str(tmp_path / "seed_0")
    assert command[-2:] == ["--rates", "0.125"]


def test_combine_tags_rows_and_skips_missing(tmp_path):
    for name, p50 in (("seed_0", 20.0), ("seed_1", 22.0)):
        (tmp_path / name).mkdir()
        pd.DataFrame({"policy": ["BufferedPull"], "first_decode_token_p50_s": [p50]}).to_csv(
            tmp_path / name / "summary.csv", index=False)
    out = combine(tmp_path, ["seed_0", "seed_1", "seed_9"])
    assert list(out.columns) == ["workload", "policy", "first_decode_token_p50_s"]
    assert out.workload.tolist() == ["seed_0", "seed_1"]
    assert combine(tmp_path, ["seed_9"]).empty


def test_end_to_end_dry_run(tmp_path):
    traces = []
    for k in (0, 1):
        path = tmp_path / f"seed_{k}.csv"
        pd.DataFrame({"request_id": [0, 1], "arrival_timestamp": [0.0, 1.0],
                      "prompt_size": [10, 20]}).to_csv(path, index=False)
        traces.append(str(path))
    main(["--traces", *traces, "--out", str(tmp_path / "out"), "--jobs", "2", "--",
          "--policies", "BufferedPull", "--rates", "1", "--budgets", "40", "--dry-run"])
    for k in (0, 1):
        log = (tmp_path / "out" / f"seed_{k}" / "run_matrix.log").read_text()
        assert "KV_STAGING_COPY_POLICY=kvstage.policies.BufferedPull" in log


def test_duplicate_workload_names_rejected(tmp_path):
    with pytest.raises(SystemExit):
        main(["--traces", "a/seed_0.csv", "b/seed_0.csv", "--out", str(tmp_path)])
