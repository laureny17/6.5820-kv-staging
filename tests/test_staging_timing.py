import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from splitwise_sim.performance_model import PerformanceModel
from splitwise_sim.task import PromptTask


PAGE_BYTES = 64_225_280
PCIE_GIB_PER_SECOND = PAGE_BYTES / 0.04 / 1024**3


class FixedTimingModel(PerformanceModel):
    def __init__(self, db_path):
        super().__init__()

    def get_duration(self, task, batch, instance):
        return 0.01 if isinstance(task, PromptTask) else 0.01 * task.token_size

    def get_iteration_duration(self, batch, instance):
        return 0.01

    def get_decode_step_time(self, instance, batch_size):
        return 0.01 if batch_size else 0.


@pytest.mark.parametrize(("policy", "tight", "start", "end"), [
    ("kvstage.policies.DecodeTimedOracle", False, 0.06, 0.1),
    ("kvstage.policies.DecodeTimedOracle", True, 0.1, 0.14),
    ("kvstage.policies.BufferedPull", True, 0.1, 0.14),
])
def test_copy_timing_in_simulator(tmp_path, policy, tight, start, end):
    trace = tmp_path / "input.csv"
    trace.write_text(
        "request_id,request_type,application_id,arrival_timestamp,batch_size,prompt_size,token_size\n"
        "0,2,0,0.000,1,15,11\n"
        "1,2,0,0.055,1,15,2\n"
    )
    output = tmp_path / "output"
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
        "KV_STAGING_COPY_POLICY": policy,
        "KV_STAGING_GENERATION_CAP": "17",
        "KV_STAGING_PAGE_TOKENS": "16",
        "KV_STAGING_GPU_KV_BUDGET_GIB": str((2 if tight else 4) * PAGE_BYTES / 1024**3),
        "KV_STAGING_PCIE_BANDWIDTH_GIBPS": str(PCIE_GIB_PER_SECOND),
        "KV_STAGING_CPU_BUFFER_GIB": str(2 * PAGE_BYTES / 1024**3),
    }
    command = [
        "bash", "scripts/run_kv_staging_smoke.sh", "start_state.token.max_batch_size=1",
        "performance_model._target_=tests.test_staging_timing.FixedTimingModel",
        f"trace.path={trace}", f"output_dir={output}",
    ]
    result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr

    def read_csv(name):
        with (output / name).open() as file:
            return list(csv.DictReader(file))

    events = read_csv("staging_events_0.csv")

    def event(request_id, name):
        return next(float(row["t"]) for row in events
                    if row["request_id"] == request_id and row["event"] == name)

    batch_start = event("0", "decode_admit")
    assert event("0", "complete") - batch_start == pytest.approx(0.1)
    assert event("1", "net_end") < batch_start + 0.06
    assert event("1", "pcie_start") - batch_start == pytest.approx(start)
    assert event("1", "pcie_end") - batch_start == pytest.approx(end)
    assert {row["request_id"] for row in events if row["event"] == "complete"} == {"0", "1"}

    gpu = read_csv("gpu_kv_pages_0.csv")
    assert any(row["event"] == "grow" for row in gpu)
    assert all(int(row["occupied_pages"]) + int(row["headroom_pages"]) <= int(row["capacity_pages"])
               for row in gpu)
    assert int(gpu[-1]["occupied_pages"]) == int(gpu[-1]["headroom_pages"]) == 0
    cpu = read_csv("cpu_staging.csv")
    assert all(0 <= float(row["reserved_bytes"]) <= int(row["capacity_bytes"]) for row in cpu)
    assert float(cpu[-1]["reserved_bytes"]) == 0


def run_trace(tmp_path, policy, trace_rows, slots):
    """Run the trace with the given decode slots, spare GPU pages, and 40 ms copies; return event times."""
    trace = tmp_path / "input.csv"
    trace.write_text(
        "request_id,request_type,application_id,arrival_timestamp,batch_size,prompt_size,token_size\n"
        + trace_rows
    )
    output = tmp_path / "output"
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
        "KV_STAGING_COPY_POLICY": policy,
        "KV_STAGING_GENERATION_CAP": "17",
        "KV_STAGING_PAGE_TOKENS": "16",
        "KV_STAGING_GPU_KV_BUDGET_GIB": str(20 * PAGE_BYTES / 1024**3),
        "KV_STAGING_PCIE_BANDWIDTH_GIBPS": str(PCIE_GIB_PER_SECOND),
        "KV_STAGING_CPU_BUFFER_GIB": str(10 * PAGE_BYTES / 1024**3),
    }
    command = [
        "bash", "scripts/run_kv_staging_smoke.sh", f"start_state.token.max_batch_size={slots}",
        "performance_model._target_=tests.test_staging_timing.FixedTimingModel",
        f"trace.path={trace}", f"output_dir={output}",
    ]
    result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    times = {}
    with (output / "staging_events_0.csv").open() as file:
        for row in csv.DictReader(file):
            times.setdefault((row["request_id"], row["event"]), float(row["t"]))
    return times


def test_pull_copies_one_request_per_free_slot(tmp_path):
    """
    Request 0 keeps one of two slots busy. Request 1's copy claims the other, so
    request 2 must not copy until a slot really frees, even though request 1
    only joins the batch at the next step boundary after its copy lands.
    """
    rows = "0,2,0,0.000,1,15,17\n1,2,0,0.033,1,15,17\n2,2,0,0.034,1,15,17\n"
    t = run_trace(tmp_path, "kvstage.policies.BufferedPull", rows, slots=2)
    assert t["1", "pcie_end"] < t["0", "complete"]
    assert t["2", "pcie_start"] >= t["0", "complete"] - 1e-9


def test_running_request_is_never_bumped(tmp_path):
    """With every request staged early, each still decodes start to finish (15 steps of 10 ms)."""
    rows = "0,2,0,0.000,1,15,16\n1,2,0,0.001,1,15,16\n2,2,0,0.002,1,15,16\n"
    t = run_trace(tmp_path, "kvstage.policies.EagerStaged", rows, slots=1)
    assert t["1", "pcie_end"] < t["0", "complete"]
    for request in "012":
        assert t[request, "complete"] - t[request, "decode_admit"] == pytest.approx(0.15)
