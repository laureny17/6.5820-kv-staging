import pytest

from kvstage.interface import RecheckAt, StartCopy
from kvstage.policies import DEFAULT_HISTORY, DecodeTimedPredicted
from tests.fake_state import make_active, make_state

STEP = 0.02   # seconds per decode iteration
COPY = 0.04   # make_request() default est_copy_time


@pytest.fixture
def history(tmp_path):
    # Past outputs 10, 20, 30, 40 -> after 15 tokens, median left is 15.
    path = tmp_path / "history.csv"
    path.write_text("token_size\n10\n20\n30\n40\n")
    return path


def full_batch(generated_tokens):
    """Batch full; one active request, no ground truth (as the simulator sends it)."""
    return make_state(now=0.0, next_step_end=0.02, free_slots=0,
                      active=(make_active(generated_tokens=generated_tokens),),
                      step_time=lambda batch: STEP)


def test_times_copy_from_estimated_remaining_length(history):
    policy = DecodeTimedPredicted(history, generation_cap=512, margin_copies=0)
    # Estimate 15 left -> slot opens at 0.02 + 14 * 0.02 = 0.30; copy starts 0.26.
    decision = policy.decide(full_batch(generated_tokens=15))
    assert isinstance(decision, RecheckAt)
    assert decision.time == pytest.approx(0.30 - COPY)


@pytest.mark.parametrize("margin_copies", [0.5, 1.0])
def test_margin_is_in_copy_times(history, margin_copies):
    policy = DecodeTimedPredicted(history, generation_cap=512, margin_copies=margin_copies)
    decision = policy.decide(full_batch(generated_tokens=15))
    assert decision.time == pytest.approx(0.30 - COPY - margin_copies * COPY)


def test_does_not_use_ground_truth(history):
    policy = DecodeTimedPredicted(history, generation_cap=512)
    assert not policy.uses_true_remaining_tokens
    # true_remaining_tokens is None in full_batch(); the policy must not need it.
    assert policy.decide(full_batch(generated_tokens=39)) == StartCopy(1)


def test_reads_settings_from_environment(history, monkeypatch):
    monkeypatch.setenv("KV_STAGING_PREDICTOR_HISTORY", str(history))
    monkeypatch.setenv("KV_STAGING_GENERATION_CAP", "25")
    monkeypatch.setenv("KV_STAGING_PREDICTOR_MARGIN", "0.5")
    policy = DecodeTimedPredicted()
    assert policy.margin_copies == 0.5
    assert policy.table.generation_cap == 25
    assert policy.name == "decode_timed_predicted_m0.5"


def test_default_history_trace_loads(monkeypatch):
    for var in ("KV_STAGING_PREDICTOR_HISTORY", "KV_STAGING_GENERATION_CAP",
                "KV_STAGING_PREDICTOR_MARGIN"):
        monkeypatch.delenv(var, raising=False)
    policy = DecodeTimedPredicted()
    assert policy.table.generation_cap == 512
    assert DEFAULT_HISTORY.exists()
    assert policy.name == "decode_timed_predicted_m0"
