from kvstage.policies import BufferedPull, BufferedPullSmallestFirst
from tests.fake_state import GB, make_network_state, make_state, make_transfer


def test_smallest_remaining_transfer_gets_whole_link():
    state = make_network_state(make_transfer(1, 8 * GB),
                               make_transfer(2, 1 * GB),
                               make_transfer(3, 4 * GB))
    assert BufferedPullSmallestFirst().network_weights(state) == {1: 0.0, 2: 1.0, 3: 0.0}


def test_compares_bytes_left_not_total_size():
    # Request 1 is bigger overall but nearly done.
    state = make_network_state(make_transfer(1, 1 * GB, kv_bytes=8 * GB),
                               make_transfer(2, 2 * GB))
    assert BufferedPullSmallestFirst().network_weights(state) == {1: 1.0, 2: 0.0}


def test_tie_goes_to_oldest_transfer():
    state = make_network_state(make_transfer(1, 2 * GB), make_transfer(2, 2 * GB))
    assert BufferedPullSmallestFirst().network_weights(state) == {1: 1.0, 2: 0.0}


def test_no_transfers_no_weights():
    assert BufferedPullSmallestFirst().network_weights(make_network_state()) == {}


def test_copy_rule_is_unchanged_from_buffered_pull():
    for state in (make_state(), make_state(free_slots=0), make_state(pcie_busy=True)):
        assert BufferedPullSmallestFirst().decide(state) == BufferedPull().decide(state)


# --- admission-triggered pull -----------------------------------------------

from kvstage.policies import AdmissionPullOracle, AdmissionPullPredicted  # noqa: E402
from tests.fake_state import make_active  # noqa: E402

LINK = 25 * GB   # bytes/s; a 5 GB transfer takes 0.2 s
STEP = 0.1       # seconds per decode step


def full_batch(now, remaining, *transfers, **overrides):
    """One-slot batch, full; its request finishes at now + remaining * STEP."""
    fields = dict(now=now, free_slots=0, link_bandwidth=LINK, step_time=lambda b: STEP,
                  active=(make_active(true_remaining_tokens=remaining),))
    fields.update(overrides)
    return make_network_state(*transfers, **fields)


def test_sends_right_away_when_a_slot_is_free():
    state = make_network_state(make_transfer(1, 5 * GB), free_slots=1, link_bandwidth=LINK)
    assert AdmissionPullOracle().network_weights(state) == {1: 1.0}


def test_holds_transfer_until_it_would_arrive_just_in_time():
    # Slot frees at 1.0 s; 5 GB takes 0.2 s -> start sending at 0.8 s.
    policy = AdmissionPullOracle()
    assert policy.network_weights(full_batch(0.0, 10, make_transfer(1, 5 * GB))) == {1: 0.0}
    assert policy.network_weights(full_batch(0.8, 2, make_transfer(1, 5 * GB))) == {1: 1.0}


def test_requests_past_the_network_take_the_earliest_slots():
    # Free slot now, but one request is already queued for PCIe and will take it.
    # The next slot is the active request's, at 1.0 s.
    state = full_batch(0.0, 10, make_transfer(1, 5 * GB), free_slots=1, queued_ahead=1)
    assert AdmissionPullOracle().network_weights(state) == {1: 0.0}


def test_transfers_beyond_available_slots_wait():
    state = make_network_state(make_transfer(1, 5 * GB), make_transfer(2, 5 * GB),
                               free_slots=1, link_bandwidth=LINK)
    assert AdmissionPullOracle().network_weights(state) == {1: 1.0, 2: 0.0}


def test_copy_rule_is_unchanged_from_buffered_pull():
    for state in (make_state(), make_state(free_slots=0), make_state(pcie_busy=True)):
        assert AdmissionPullOracle().decide(state) == BufferedPull().decide(state)


def test_predicted_version_uses_table_not_ground_truth(tmp_path):
    history = tmp_path / "history.csv"
    history.write_text("token_size\n10\n20\n30\n40\n")
    policy = AdmissionPullPredicted(history, generation_cap=512)
    assert not policy.uses_true_remaining_tokens

    def state(generated_tokens):   # no ground truth, like the simulator sends it
        return make_network_state(make_transfer(1, 5 * GB), free_slots=0, link_bandwidth=LINK,
                                  step_time=lambda b: STEP,
                                  active=(make_active(generated_tokens=generated_tokens),))

    # After 15 tokens the table says ~15 left: slot at 1.5 s, send at 1.3 s. Hold.
    assert policy.network_weights(state(15)) == {1: 0.0}
    # After 39 tokens it says 1 left: slot at 0.1 s, already late. Send.
    assert policy.network_weights(state(39)) == {1: 1.0}


def test_smallest_first_skips_transfers_that_cannot_get_buffer_space():
    # The deadlock from the first matrix: three started transfers hold almost
    # all of the CPU buffer; a smaller new one can't fit. It must not win.
    state = make_network_state(make_transfer(1, 8 * GB, kv_bytes=14 * GB, started=True),
                               make_transfer(2, 6 * GB, kv_bytes=14 * GB, started=True),
                               make_transfer(3, 3 * GB),             # not started, needs 3 GB
                               cpu_buffer_free=2 * GB)
    assert BufferedPullSmallestFirst().network_weights(state) == {1: 0.0, 2: 1.0, 3: 0.0}


def test_smallest_first_new_transfer_wins_when_it_fits():
    state = make_network_state(make_transfer(1, 8 * GB, kv_bytes=14 * GB, started=True),
                               make_transfer(2, 3 * GB),
                               cpu_buffer_free=4 * GB)
    assert BufferedPullSmallestFirst().network_weights(state) == {1: 0.0, 2: 1.0}


def test_smallest_first_falls_back_to_equal_share_when_nothing_can_move():
    state = make_network_state(make_transfer(1, 5 * GB), make_transfer(2, 3 * GB),
                               cpu_buffer_free=1 * GB)
    assert BufferedPullSmallestFirst().network_weights(state) == {1: 1.0, 2: 1.0}
