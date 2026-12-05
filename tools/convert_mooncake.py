"""
Convert a Mooncake trace (JSONL) into a SplitwiseSim request trace (CSV).

Source: https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces
(conversation_trace.jsonl, 12,031 requests over ~59 min).

Mooncake rows look like:
    {"timestamp": 27482, "input_length": 6955, "output_length": 52, "hash_ids": [...]}
with timestamp in milliseconds.

SplitwiseSim expects the columns in traces/test_trace.csv, with
arrival_timestamp in seconds.

Usage:
    python tools/convert_mooncake.py conversation_trace.jsonl traces/out.csv \
        --n 100 [--start 0] [--min-output 2] [--max-prompt 8192]
"""

import argparse
import json
import sys

import pandas as pd

COLUMNS = ["request_id", "request_type", "application_id", "arrival_timestamp",
           "batch_size", "prompt_size", "token_size"]
GENERATIVE_LLM = 2  # request.RequestType.GENERATIVE_LLM


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def convert(records, n=None, start=0, min_output=2, max_prompt=None):
    """
    Skip the first `start` raw records, drop rows outside the length filters,
    keep the next `n`, and return a SplitwiseSim trace DataFrame.

    min_output: SplitwiseSim's decode task runs token_size - 1 tokens, so
        requests with output_length < 2 have no decode phase.
    max_prompt: optional cap to stay inside the performance profile's range.

    Arrival times are shifted so the first kept request arrives at t=0.
    Returns (df, stats) where stats counts what was filtered and
    stats["next_start"] is the raw index right after the last record looked
    at, so a following segment can start there with no overlap.
    """
    stats = {"skipped_start": min(start, len(records)),
             "excluded_short_output": 0, "excluded_long_prompt": 0}
    kept = []
    next_start = len(records)
    for i in range(start, len(records)):
        if n is not None and len(kept) == n:
            next_start = i
            break
        r = records[i]
        if r["output_length"] < min_output:
            stats["excluded_short_output"] += 1
            continue
        if max_prompt is not None and r["input_length"] > max_prompt:
            stats["excluded_long_prompt"] += 1
            continue
        kept.append(r)
    stats["kept"] = len(kept)
    stats["next_start"] = max(next_start, start)

    t0 = kept[0]["timestamp"] if kept else 0
    df = pd.DataFrame({
        "request_id": range(len(kept)),
        "request_type": GENERATIVE_LLM,
        "application_id": 0,
        "arrival_timestamp": [(r["timestamp"] - t0) / 1000.0 for r in kept],
        "batch_size": 1,
        "prompt_size": [r["input_length"] for r in kept],
        "token_size": [r["output_length"] for r in kept],
    }, columns=COLUMNS)
    return df, stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="Mooncake JSONL trace")
    p.add_argument("output", help="output CSV path")
    p.add_argument("--n", type=int, default=None, help="requests to keep (default: all)")
    p.add_argument("--start", type=int, default=0, help="raw records to skip first")
    p.add_argument("--min-output", type=int, default=2)
    p.add_argument("--max-prompt", type=int, default=None)
    args = p.parse_args(argv)

    df, stats = convert(read_jsonl(args.input), n=args.n, start=args.start,
                        min_output=args.min_output, max_prompt=args.max_prompt)
    df.to_csv(args.output, index=False)
    print(f"wrote {args.output}: {stats}", file=sys.stderr)


if __name__ == "__main__":
    main()
