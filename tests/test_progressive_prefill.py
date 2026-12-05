import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_groups_overlap_prefill_and_all_gate_decode(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
        "KV_STAGING_COPY_POLICY": "kvstage.policies.ProgressivePrefill",
        "KV_STAGING_CPU_BUFFER_GIB": "3",
        "KV_STAGING_GPU_KV_BUDGET_GIB": "16",
        "KV_STAGING_GENERATION_CAP": "128",
        "KV_STAGING_NETWORK_BANDWIDTH_GIBPS": "25",
        "KV_STAGING_PCIE_BANDWIDTH_GIBPS": "32",
    }
    result = subprocess.run(
        ["bash", "scripts/run_kv_staging_smoke.sh", "trace.path=results/kv_transfer_overlap/input.csv",
         f"output_dir={tmp_path}"], cwd=root, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    def read(name):
        with (tmp_path / name).open(newline="") as file:
            return list(csv.DictReader(file))

    events = read("staging_events_0.csv")
    assert {r["request_id"] for r in events if r["event"] == "complete"} == {"0", "1", "2"}
    for request_id in ("0", "1", "2"):
        rows = [r for r in events if r["request_id"] == request_id]
        milestones = {r["event"]: float(r["t"]) for r in rows if "_group_" not in r["event"]}
        ready = [float(r["t"]) for r in rows if r["event"] == "net_group_ready"]
        prefill_start = milestones["prefill_start"]
        prefill_end = milestones["prefill_end"]
        assert ready == pytest.approx([prefill_start + i * (prefill_end - prefill_start) / 4
                                       for i in range(1, 5)])
        network = {r["detail"]: float(r["t"]) for r in rows if r["event"] == "net_group_end"}
        copied = {r["detail"]: float(r["t"]) for r in rows if r["event"] == "pcie_group_end"}
        assert len(copied) == 4 and copied.keys() == network.keys()
        assert all(network[group] < copied[group] <= milestones["decode_admit"] for group in copied)
        assert sum(r["event"] == "pages_alloc" and r["detail"] == "staged" for r in rows) == 1
        if request_id == "0":
            assert milestones["pcie_start"] < prefill_end

    cpu = read("cpu_staging.csv")
    assert all(0 <= float(r["reserved_bytes"]) <= int(r["capacity_bytes"]) for r in cpu)
    assert float(cpu[-1]["reserved_bytes"]) == 0
    gpu = read("gpu_kv_pages_0.csv")
    assert all(int(r["occupied_pages"]) + int(r["headroom_pages"]) <= int(r["capacity_pages"]) for r in gpu)
    assert int(gpu[-1]["occupied_pages"]) == int(gpu[-1]["headroom_pages"]) == 0
