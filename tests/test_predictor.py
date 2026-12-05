import pytest

from kvstage.predictor import RemainingLengthTable


def test_median_over_requests_still_running():
    table = RemainingLengthTable([10, 20, 30, 40], generation_cap=512)
    assert table.estimate(1) == 24       # median of 9, 19, 29, 39
    assert table.estimate(15) == 15      # only 20, 30, 40 still running: 5, 15, 25
    assert table.estimate(35) == 5       # only 40 left


def test_cap_applies_before_computing_medians():
    # 900 and 600 become 100 under a cap of 100.
    table = RemainingLengthTable([50, 900, 600], generation_cap=100)
    assert table.estimate(60) == 40      # 100 - 60, for both capped requests


def test_beyond_all_history_guesses_one_more_token():
    table = RemainingLengthTable([10, 20], generation_cap=512)
    assert table.estimate(25) == 1
    assert table.estimate(512) == 1
    assert table.estimate(10_000) == 1


def test_estimate_is_never_below_one():
    table = RemainingLengthTable([5, 5, 5], generation_cap=512)
    assert all(table.estimate(g) >= 1 for g in range(0, 20))


def test_from_trace_reads_token_size(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("request_id,token_size\n0,10\n1,30\n")
    assert RemainingLengthTable.from_trace(path, generation_cap=512).estimate(1) == 19


def test_needs_history():
    with pytest.raises(ValueError):
        RemainingLengthTable([], generation_cap=512)
