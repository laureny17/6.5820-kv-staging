import json

import pandas as pd
import pytest

from tools.make_synthetic_traces import main, mean_arrival_rate, synthesize


def source():
    # 6 requests over 10 s: 5 gaps, so 0.5 requests per second.
    return pd.DataFrame({"request_id": range(6), "request_type": 2, "application_id": 0,
                         "arrival_timestamp": [0.0, 0.0, 2.0, 4.0, 4.0, 10.0], "batch_size": 1,
                         "prompt_size": [100, 200, 300, 400, 500, 600],
                         "token_size": [10, 20, 30, 40, 50, 60]})


def test_mean_rate_counts_gaps_over_span():
    assert mean_arrival_rate(source()) == pytest.approx(0.5)


def test_same_seed_same_trace_different_seed_different_trace():
    a, b, c = synthesize(source(), 50, 1), synthesize(source(), 50, 1), synthesize(source(), 50, 2)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_keeps_each_size_pair_together():
    pairs = set(zip(source().prompt_size, source().token_size))
    out = synthesize(source(), 200, 0)
    assert set(zip(out.prompt_size, out.token_size)) <= pairs


def test_format_matches_source():
    out = synthesize(source(), 20, 0)
    assert list(out.columns) == list(source().columns)
    assert out.request_id.tolist() == list(range(20))
    assert out.arrival_timestamp.iloc[0] == 0.0
    assert out.arrival_timestamp.is_monotonic_increasing


def test_arrival_rate_close_to_source():
    out = synthesize(source(), 20000, 0)
    assert mean_arrival_rate(out) == pytest.approx(0.5, rel=0.03)


def test_explicit_rate_and_bad_inputs():
    assert mean_arrival_rate(synthesize(source(), 20000, 0, rate=2.0)) == pytest.approx(2.0, rel=0.03)
    with pytest.raises(ValueError):
        synthesize(source(), 0, 0)
    with pytest.raises(ValueError):
        synthesize(source(), 10, 0, rate=0)


def test_main_writes_one_trace_per_seed(tmp_path):
    src = tmp_path / "replay.csv"
    source().to_csv(src, index=False)
    main(["--source", str(src), "--n", "30", "--seeds", "3", "7", "--out-dir", str(tmp_path / "syn")])
    assert len(pd.read_csv(tmp_path / "syn" / "seed_3.csv")) == 30
    assert len(pd.read_csv(tmp_path / "syn" / "seed_7.csv")) == 30
    meta = json.loads((tmp_path / "syn" / "synthetic.json").read_text())
    assert meta["seeds"] == [3, 7] and meta["arrival_rate_per_s"] == pytest.approx(0.5)
