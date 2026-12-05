import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kvstage.interface import WAIT_FOR_EVENT, CopyPolicy, RecheckAt, StartCopy
from splitwise_sim.performance_model import PerformanceModel
from splitwise_sim.task import PromptTask


PAGE_BYTES = 64_225_280
PCIE_GIB_PER_SECOND = PAGE_BYTES / 0.04 / 1024**3
FIRST_ADMISSION = 0.01 + PAGE_BYTES / (25 * 1024**3) + 0.04
SLOT_RELEASE = FIRST_ADMISSION + 0.1


class FixedTimingModel(PerformanceModel):
    def __init__(self, db_path):
        super().__init__()

    def get_duration(self, task, batch, instance):
        return 0.01 if isinstance(task, PromptTask) else 0.01 * task.token_size

    def get_iteration_duration(self, batch, instance):
        return 0.01

    def get_decode_step_time(self, instance, batch_size):
        return 0.01 if batch_size else 0.


class ScriptedTimingPolicy(CopyPolicy):
    """Use the fixture's known slot boundary to exercise real controller timers."""

    name = "timing_fixture"

    def decide(self, state):
        request = state.next_request
        if not request.kv_ready or request.pages_needed > state.free_pages or state.pcie_busy:
            return WAIT_FOR_EVENT
        start = SLOT_RELEASE - request.est_copy_time
        if state.free_slots or state.now >= start:
            return StartCopy(request.request_id)
        return RecheckAt(start)


@pytest.mark.parametrize(("policy", "tight", "start", "end"), [
    ("tests.test_staging_timing.ScriptedTimingPolicy", False, 0.06, 0.1),
    ("tests.test_staging_timing.ScriptedTimingPolicy", True, 0.1, 0.14),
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
