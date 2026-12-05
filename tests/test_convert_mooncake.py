import json

import pandas as pd
import pytest

from tools.convert_mooncake import COLUMNS, convert, main


def rec(ts, inp, out):
    return {"timestamp": ts, "input_length": inp, "output_length": out, "hash_ids": [0]}


def test_maps_fields_and_converts_ms_to_seconds():
    df, _ = convert([rec(1000, 500, 20), rec(3500, 800, 40)])
    assert list(df.columns) == COLUMNS
    assert df["arrival_timestamp"].tolist() == [0.0, 2.5]  # rebased, ms -> s
    assert df["prompt_size"].tolist() == [500, 800]
    assert df["token_size"].tolist() == [20, 40]
    assert df["request_id"].tolist() == [0, 1]
    assert (df["request_type"] == 2).all()


def test_filters_and_counts():
    records = [rec(0, 100, 1), rec(10, 9000, 5), rec(20, 100, 5), rec(30, 200, 6)]
    df, stats = convert(records, max_prompt=8192)
    assert df["prompt_size"].tolist() == [100, 200]
    assert stats == {"skipped_start": 0, "excluded_short_output": 1,
                     "excluded_long_prompt": 1, "kept": 2, "next_start": 4}


def test_start_and_n_select_a_segment():
    records = [rec(i * 1000, 100, 5) for i in range(10)]
    df, _ = convert(records, start=3, n=4)
    assert len(df) == 4
    assert df["arrival_timestamp"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_next_start_chains_segments_without_overlap():
    # Record 2 is filtered out; segments must still tile the raw trace.
    records = [rec(i * 1000, 100, 1 if i == 2 else 5) for i in range(8)]
    first, stats = convert(records, n=3)
    assert stats["next_start"] == 4          # looked at records 0-3, kept 0, 1, 3
    second, stats2 = convert(records, start=stats["next_start"])
    assert len(first) + len(second) == 7     # every usable record exactly once
    assert stats2["next_start"] == 8


def test_cli_output_loads_with_trace_reader(tmp_path):
    trace = pytest.importorskip("splitwise_sim.trace", reason="needs simulator deps")
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(rec(i * 100, 256, 8)) for i in range(5)))
    out = tmp_path / "out.csv"
    main([str(src), str(out), "--n", "3"])

    assert len(pd.read_csv(out)) == 3
    loaded = trace.Trace.from_csv(str(out))
    assert loaded.num_requests == 3
    assert loaded.requests[2].prompt_size == 256
