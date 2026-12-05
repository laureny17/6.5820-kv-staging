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
