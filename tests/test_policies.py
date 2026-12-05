import pytest

from kvstage.interface import WAIT_FOR_EVENT, KVLocation, StartCopy
from kvstage.policies import BufferedPull, DirectPush, EagerStaged
from tests.fake_state import GB, make_request, make_state

START = StartCopy(request_id=1)


# Situations where a CPU-staged copy must not start, whatever the policy.
BLOCKED = {
    "empty_queue": make_state(next_request=None),
    "kv_not_ready": make_state(next_request=make_request(kv_bytes_in_cpu=1 * GB)),
    "no_pages": make_state(free_pages=100),
    "pcie_busy": make_state(pcie_busy=True),
}


@pytest.mark.parametrize("policy", [BufferedPull(), EagerStaged()], ids=lambda p: p.name)
@pytest.mark.parametrize("state", BLOCKED.values(), ids=BLOCKED.keys())
def test_staged_policies_wait_when_copy_impossible(policy, state):
    assert policy.decide(state) == WAIT_FOR_EVENT


@pytest.mark.parametrize("policy", [BufferedPull(), EagerStaged()], ids=lambda p: p.name)
def test_staged_policies_copy_when_everything_ready(policy):
    assert policy.decide(make_state()) == START


def test_exact_page_fit_is_enough():
    assert EagerStaged().decide(make_state(free_pages=256)) == START


def test_pull_and_eager_differ_only_on_decode_slot():
    # Pages free but the decode batch is full: eager copies early, pull waits.
    state = make_state(free_slots=0)
    assert EagerStaged().decide(state) == START
    assert BufferedPull().decide(state) == WAIT_FOR_EVENT


class TestDirectPush:
    def test_reserves_at_prefill_start_only_if_pages_free(self):
        assert DirectPush().reserve_at_prefill_start(pages_needed=256, free_pages=256)
        assert not DirectPush().reserve_at_prefill_start(pages_needed=256, free_pages=255)

    def test_starts_transfer_once_pages_free(self):
        req = make_request(kv_location=KVLocation.PREFILL_GPU, kv_bytes_in_cpu=0,
                           est_kv_ready_time=None)
        assert DirectPush().decide(make_state(next_request=req, free_pages=100)) == WAIT_FOR_EVENT
        assert DirectPush().decide(make_state(next_request=req)) == START

    def test_does_not_wait_on_pcie(self):
        # Push bypasses the CPU buffer, so PCIe being busy is irrelevant.
        req = make_request(kv_location=KVLocation.PREFILL_GPU, kv_bytes_in_cpu=0)
        assert DirectPush().decide(make_state(next_request=req, pcie_busy=True)) == START


def test_staged_policies_never_reserve_at_prefill_start():
    for policy in (BufferedPull(), EagerStaged()):
        assert not policy.reserve_at_prefill_start(pages_needed=1, free_pages=10**6)
