# Arrival-rate pilot

Buffered pull replayed the same 100 Mooncake requests at eight arrival-rate multipliers. Every run completed all requests after draining. The setup used four decode slots and the 160 GiB GPU KV budget from the [pull–oracle checkpoint](../pull_oracle_checkpoint/README.md). Each multiplier divides the original arrival timestamps by that value, preserving request order and simultaneous arrivals.

| Candidate load | Arrival multiplier | Decode-slot utilization during arrivals | Still in system at last arrival | Time to drain |
|---|---:|---:|---:|---:|
| Light | 0.25× | 40.8% | 6 | 14.0 s |
| Near saturation | 0.60× | 88.2% | 16 | 25.7 s |
| Overloaded | 1.00× | 84.9% | 52 | 76.2 s |

Utilization is occupied decode-slot seconds divided by the four slots' available seconds through the last arrival. The still-in-system count includes requests in service and in queues. The 2× run left 78 requests in the system at its last arrival and also showed prefill memory pressure. The 1× run is the initial overloaded candidate because it already produces a substantial backlog.

## Check at 40 GiB

| Arrival multiplier | Decode-slot utilization during arrivals | Still in system at last arrival | Time to drain |
|---:|---:|---:|---:|
| 0.25× | 40.5% | 7 | 23.9 s |
| 0.60× | 47.3% | 55 | 118.8 s |
| 1.00× | 43.7% | 74 | 165.6 s |

All 100 requests completed in each tight-budget run. At 0.60×, the 40 GiB run was already overloaded despite using fewer than half the decode slots during arrivals. GPU-page waits totaled 206 request-seconds, versus zero at 160 GiB. Keep the same provisional rates across both budgets to compare their response to identical offered load. The load labels describe the 160 GiB reference. Recheck the multipliers on the held-out trace before freezing the full matrix. Decode timing calibration remains open. [Side-by-side budget data](budget_check.csv)

The [summary CSV](summary.csv) reports all eight 160 GiB runs. To reproduce a trial, set `scale` to any value in the CSV and `budget` to 40 or 160. Run from the repository root in Python 3.11.

```bash
scale=0.6
budget=160
mkdir -p .results/rate_pilot
python - "$scale" <<'PY'
import csv
import sys
from pathlib import Path

scale = float(sys.argv[1])
with open("traces/mooncake_conv_100.csv", newline="") as source:
    reader = csv.DictReader(source)
    output = Path(".results/rate_pilot") / f"trace_{scale:g}.csv"
    with output.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, reader.fieldnames)
        writer.writeheader()
        for row in reader:
            row["arrival_timestamp"] = float(row["arrival_timestamp"]) / scale
            writer.writerow(row)
PY
KV_STAGING_GENERATION_CAP=128 KV_STAGING_GPU_KV_BUDGET_GIB="$budget" KV_STAGING_COPY_POLICY=kvstage.policies.BufferedPull \
  bash scripts/run_kv_staging_smoke.sh trace.path=".results/rate_pilot/trace_$scale.csv" \
  start_state.token.max_batch_size=4 "output_dir=.results/rate_pilot/replay_${budget}_${scale}"
```
