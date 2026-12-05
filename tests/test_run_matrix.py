import pandas as pd
import pytest

from tools.run_matrix import scale_arrivals, write_scaled_trace


def trace():
    return pd.DataFrame({"request_id": [0, 1, 2],
                         "arrival_timestamp": [0.0, 0.0, 6.0],
                         "prompt_size": [100, 200, 300]})


def test_higher_multiplier_means_faster_arrivals():
    scaled = scale_arrivals(trace(), 2.0)
    assert scaled["arrival_timestamp"].tolist() == [0.0, 0.0, 3.0]
    assert scale_arrivals(trace(), 0.5)["arrival_timestamp"].tolist() == [0.0, 0.0, 12.0]


def test_everything_but_arrivals_is_unchanged():
    original = trace()
    scaled = scale_arrivals(original, 4.0)
    assert scaled["prompt_size"].tolist() == [100, 200, 300]
    assert original["arrival_timestamp"].tolist() == [0.0, 0.0, 6.0]  # input untouched


def test_rejects_nonpositive_multiplier():
    with pytest.raises(ValueError):
        scale_arrivals(trace(), 0)


def test_scaled_trace_written_once_per_multiplier(tmp_path):
    src = tmp_path / "trace.csv"
    trace().to_csv(src, index=False)
    path = write_scaled_trace(src, 0.6, tmp_path / "traces")
    assert path.name == "trace_0.6.csv"
    assert pd.read_csv(path)["arrival_timestamp"].tolist() == pytest.approx([0.0, 0.0, 10.0])
    assert write_scaled_trace(src, 0.6, tmp_path / "traces") == path
