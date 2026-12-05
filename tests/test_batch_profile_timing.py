from pathlib import Path
from types import SimpleNamespace

import pytest

from kvstage.timing import BatchProfilePerformanceModel


def test_decode_profile_interpolates_by_batch_at_fixed_prompt(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr("splitwise_sim.performance_model.get_original_cwd", lambda: str(root))
    timing = BatchProfilePerformanceModel("data/perf_model.csv", decode_prompt_tokens=512)
    model = SimpleNamespace(name="bloom-176b", parallelism=SimpleNamespace(tensor_parallelism=8))
    worker = SimpleNamespace(model=model, processors=[SimpleNamespace(name="a100-80gb")])

    assert timing.get_decode_step_time(worker, 0) == 0
    assert timing.get_decode_step_time(worker, 1) == pytest.approx(0.04931298)
    assert timing.get_decode_step_time(worker, 3) == pytest.approx(0.05049718)
    with pytest.raises(ValueError, match="outside the profile range"):
        timing.get_decode_step_time(worker, 65)
