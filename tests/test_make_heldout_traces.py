import json

import pandas as pd

from tools.make_heldout_traces import main


def test_split_is_disjoint_and_recorded(tmp_path):
    # 10 raw records; record 3 has a 1-token output and is filtered out.
    raw = tmp_path / "raw.jsonl"
    raw.write_text("\n".join(json.dumps({"timestamp": i * 1000, "input_length": 100 + i,
                                         "output_length": 1 if i == 3 else 50})
                             for i in range(10)))
    main(["--raw", str(raw), "--out-dir", str(tmp_path), "--history-n", "4"])

    history = pd.read_csv(tmp_path / "mooncake_conv_history.csv")
    replay = pd.read_csv(tmp_path / "mooncake_conv_replay.csv")
    split = json.loads((tmp_path / "mooncake_conv_split.json").read_text())

    assert len(history) == 4 and len(replay) == 5        # 9 usable, none lost
    assert set(history.prompt_size).isdisjoint(replay.prompt_size)
    assert split["split_at_raw_index"] == 5                 # records 0-4 seen by history
    assert replay.arrival_timestamp.iloc[0] == 0.0      # replay rebased to t=0
