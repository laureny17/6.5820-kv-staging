"""
Split the Mooncake conversation trace into two non-overlapping sets of requests:
one the predictor computes its statistics from, and one the simulator runs
experiments on.

The remaining-length predictor is a table of median output lengths computed
from past requests. It must not be tested on the same requests its table came
from, or it would look unrealistically accurate. So, in arrival order:

    first --history-n usable requests -> mooncake_conv_history.csv
        Used only to build the predictor's lookup table. Never simulated.
    every later usable request        -> mooncake_conv_replay.csv
        The workload the simulator runs for every policy; all reported
        results come from these.

Usage (from the repo root):
    python -m tools.make_heldout_traces

Writes:
    traces/mooncake_conv_history.csv  (predictor input)
    traces/mooncake_conv_replay.csv   (simulator input)
    traces/mooncake_conv_split.json   (split point, filters, counts)
The raw trace is downloaded once to traces/raw/ (git-ignored).
"""

import argparse
import json
import sys
from pathlib import Path

import requests

from tools.convert_mooncake import convert, read_jsonl

URL = ("https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/"
       "FAST25-release/traces/conversation_trace.jsonl")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--history-n", type=int, default=2000)
    p.add_argument("--max-prompt", type=int, default=8192)
    p.add_argument("--min-output", type=int, default=2)
    p.add_argument("--raw", type=Path, default=Path("traces/raw/conversation_trace.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("traces"))
    args = p.parse_args(argv)

    if not args.raw.exists():
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}", file=sys.stderr)
        # Use requests rather than Python's built-in urllib: urllib can fail
        # with an SSL error on some Mac Python installs, requests doesn't.
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        args.raw.write_bytes(response.content)
    records = read_jsonl(args.raw)

    filters = dict(min_output=args.min_output, max_prompt=args.max_prompt)
    history, history_stats = convert(records, n=args.history_n, **filters)
    replay, replay_stats = convert(records, start=history_stats["next_start"], **filters)

    history.to_csv(args.out_dir / "mooncake_conv_history.csv", index=False)
    replay.to_csv(args.out_dir / "mooncake_conv_replay.csv", index=False)
    split = {"source": URL, "raw_records": len(records), "filters": filters,
             "split_at_raw_index": history_stats["next_start"],
             "history": history_stats, "replay": replay_stats}
    (args.out_dir / "mooncake_conv_split.json").write_text(json.dumps(split, indent=2) + "\n")
    print(json.dumps(split, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
