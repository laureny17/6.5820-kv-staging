# Prompt-length pilot

Each run replayed the same 100 Mooncake arrival times and output lengths. All prompts in a run were set to the same length. Both policies used 160 GiB GPU KV, four decode slots, a 64 GiB CPU buffer, 25 GiB/s network, and 32 GiB/s PCIe. Every run completed all 100 requests.

| Prompt tokens | Pull P50 (s) | Oracle P50 (s) | Oracle P99 reduction (s) | Oracle change in staged GPU GB·s |
|---:|---:|---:|---:|---:|
| 2,048 | 25.09 | 21.71 | 5.52 | −26.89 |
| 4,096 | 30.37 | 24.24 | 10.93 | −41.40 |
| 8,192 | 41.00 | 33.27 | 21.10 | −47.72 |

The 8,192-token case had the largest observed P50 and P99 reductions. The oracle used slightly less staged GPU memory-time at all three lengths. Both policies logged prefill memory pressure at 8,192 tokens, and buffered pull logged one warning at 4,096. Prompt length changes computation and KV size together in this setup. These fixed-length sample runs leave held-out validation and decode timing calibration open. [Full metrics](summary.csv)

Run from the repository root in Python 3.11.

```bash
prompt=8192
policy=DecodeTimedOracle
mkdir -p .results/prompt_pilot
python - "$prompt" <<'PY'
import csv
import sys

prompt = int(sys.argv[1])
with open("traces/mooncake_conv_100.csv", newline="") as source, \
     open(f".results/prompt_pilot/trace_{prompt}.csv", "w", newline="") as output:
    rows = csv.DictReader(source)
    writer = csv.DictWriter(output, rows.fieldnames)
    writer.writeheader()
    writer.writerows({**row, "prompt_size": prompt} for row in rows)
PY
output=".results/prompt_pilot/${prompt}_${policy}"
KV_STAGING_GENERATION_CAP=128 KV_STAGING_GPU_KV_BUDGET_GIB=160 KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
  bash scripts/run_kv_staging_smoke.sh trace.path=".results/prompt_pilot/trace_$prompt.csv" \
  start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
