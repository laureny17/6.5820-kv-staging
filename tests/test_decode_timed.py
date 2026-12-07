import pytest

from kvstage.interface import WAIT_FOR_EVENT, RecheckAt, StartCopy, WakeReason
from kvstage.policies import BufferedPull, DecodeTimedOracle
from tests.fake_state import make_active, make_state

START = StartCopy(request_id=1)
STEP = 0.02   # seconds per decode iteration in these tests
COPY = 0.04   # make_request() default est_copy_time


def full_batch(now, next_step_end, remaining, **overrides):
    """Decode batch is full; one active request with `remaining` tokens left."""
    return make_state(now=now, next_step_end=next_step_end, free_slots=0,
                      active=(make_active(true_remaining_tokens=remaining),),
                      step_time=lambda batch: STEP, **overrides)


def recheck_time(decision):
    assert isinstance(decision, RecheckAt), decision
    return decision.time


# --- hand-calculated cases from the checklist -------------------------------

def test_hand_case_spare_pages_copy_lands_when_slot_opens():
    """Slot opens at 100 ms, copy takes 40 ms, pages spare -> start at 60 ms."""
    oracle = DecodeTimedOracle()

    # t=0: 5 tokens left, current step ends at 20 ms -> finishes at 100 ms.
    assert recheck_time(oracle.decide(full_batch(0.0, 0.02, 5))) == pytest.approx(0.06)

    # t=60 ms (timer): 2 tokens left, step ends at 80 ms -> still 100 ms. Go.
    state = full_batch(0.06, 0.08, 2, reason=WakeReason.TIMER)
    assert oracle.decide(state) == START


def test_hand_case_pages_free_only_at_slot_open_matches_pull():
    """Pages free only when the slot opens -> oracle and pull both start at 100 ms."""
    oracle, pull = DecodeTimedOracle(), BufferedPull()

    before = full_batch(0.0, 0.02, 5, free_pages=100)  # needs 256
    assert oracle.decide(before) == WAIT_FOR_EVENT
    assert pull.decide(before) == WAIT_FOR_EVENT

    at_slot = make_state(now=0.10, reason=WakeReason.PAGES_FREED, free_slots=1)
    assert oracle.decide(at_slot) == START
    assert pull.decide(at_slot) == START


# --- other behavior ---------------------------------------------------------

def test_open_slot_copies_immediately():
    assert DecodeTimedOracle().decide(make_state(free_slots=1)) == START


@pytest.mark.parametrize("overrides", [dict(pcie_busy=True), dict(free_pages=0)],
                         ids=["pcie_busy", "no_pages"])
def test_waits_when_copy_impossible_even_if_slot_is_near(overrides):
    assert DecodeTimedOracle().decide(full_batch(0.0, 0.02, 1, **overrides)) == WAIT_FOR_EVENT


def test_starts_now_if_already_late():
    # Slot opens at 20 ms but the copy needs 40 ms: start immediately.
    assert DecodeTimedOracle().decide(full_batch(0.0, 0.02, 1)) == START


def test_margin_starts_copy_earlier():
    decision = DecodeTimedOracle(margin=0.02).decide(full_batch(0.0, 0.02, 5))
    assert recheck_time(decision) == pytest.approx(0.04)


def test_forecasts_earliest_finisher_with_batch_size_step_time():
    active = (make_active(100, true_remaining_tokens=50),
              make_active(101, true_remaining_tokens=10),
              make_active(102, true_remaining_tokens=30))
    state = make_state(now=0.0, next_step_end=0.01, free_slots=0, active=active,
                       step_time=lambda batch: 0.01 * batch)  # 30 ms at batch 3
    # Request 101 finishes after the current step + 9 more: 0.01 + 9 * 0.03.
    assert DecodeTimedOracle().next_slot_time(state) == pytest.approx(0.28)


def test_targets_the_slot_after_those_claimed_by_staged_requests():
    active = (make_active(100, true_remaining_tokens=5), make_active(101, true_remaining_tokens=10))
    fields = dict(now=0.0, next_step_end=0.02, free_slots=0, active=active,
                  step_time=lambda batch: STEP)
    oracle = DecodeTimedOracle()
    # Finishes at 100 and 200 ms; a staged request takes the first, so aim for the second.
    assert recheck_time(oracle.decide(make_state(claimed_finishes=1, **fields))) == pytest.approx(0.16)
    assert oracle.decide(make_state(claimed_finishes=2, **fields)) == WAIT_FOR_EVENT


def test_idle_gpu_forecast_starts_from_now():
    state = full_batch(1.0, None, 5)
    assert DecodeTimedOracle().next_slot_time(state) == pytest.approx(1.0 + 5 * STEP)


def test_oracle_requires_ground_truth():
    with pytest.raises(ValueError, match="true_remaining_tokens"):
        DecodeTimedOracle().decide(full_batch(0.0, 0.02, None))
