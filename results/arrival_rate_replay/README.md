# Arrival-rate check on the replay trace

Rechecks the arrival-rate pilot on the held-out replay trace (`traces/mooncake_conv_replay.csv`, 4,590 requests) at the 512-token output cap, before freezing the first matrix. Buffered pull replayed the same requests at eight arrival multipliers and both GPU KV budgets. Each multiplier divides every arrival timestamp, as in the [original pilot](../arrival_rate_pilot/README.md). Setup otherwise matches it: four decode slots, 64 GiB CPU buffer, 25 GiB/s network, 32 GiB/s PCIe.

**Chosen rates: 0.05× (light), 0.125× (near saturation), 0.15× (overloaded).** The labels describe the 160 GiB budget; both budgets use the same rates so they see identical traffic.

| GPU KV budget | Multiplier | Slot utilization during arrivals | In system at last arrival | Drain time (s) | First decode token P50 (s) | P99 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 160 GiB | 0.05× | 36.3% | 2 | 21 | 3.1 | 32.2 |
| 160 GiB | 0.075× | 54.4% | 3 | 21 | 3.3 | 34.6 |
| 160 GiB | 0.1× | 72.5% | 5 | 24 | 4.5 | 60.9 |
| 160 GiB | **0.125×** | **90.5%** | **17** | **57** | **19.2** | **97.6** |
| 160 GiB | 0.15× | 99.2% | 407 | 1,471 | 246.6 | 2,861.2 |
| 160 GiB | 0.2× | 99.7% | 1,458 | 5,171 | 1,634.1 | 9,393.8 |
| 160 GiB | 0.3× | 99.7% | 2,523 | 8,911 | 3,316.0 | 12,875.7 |
| 40 GiB | 0.05× | 36.3% | 5 | 28 | 21.2 | 182.6 |
| 40 GiB | 0.075× | 49.2% | 430 | 3,825 | 498.3 | 6,425.8 |
| 40 GiB | 0.1× | 51.1% | 1,370 | 11,120 | 3,109.1 | 18,804.8 |
| 40 GiB | 0.125× | 51.7% | 1,986 | 15,577 | 5,111.8 | 23,629.1 |
| 40 GiB | 0.15× | 51.9% | 2,436 | 18,547 | 6,184.6 | 25,966.5 |

Utilization is busy decode-slot time divided by available slot time from t = 0 to the last arrival. "In system" counts requests that had arrived but not completed at the last arrival. Drain time is the last completion minus the last arrival. All three come from [`tools/load_stats.py`](../../tools/load_stats.py).

Findings:

- The replay trace at the 512-token cap saturates far below the earlier candidates (0.25×, 0.6×, 1×, chosen on the 100-request sample at a 128-token cap). At 160 GiB, utilization rises steadily to 90.5% at 0.125× with a small backlog, then the system tips into overload at 0.15×.
- At 40 GiB the system is memory-bound: backlog explodes from 0.075× on while decode slots stay only about half busy. KV that cannot fit on the decode GPU backs up into the CPU buffer and then onto the prefill GPUs, which stall with hundreds of requests queued. This matches the prefill memory pressure seen in the earlier 40 GiB pilot.
- **0.025× is excluded.** Stretching arrivals 40× pushes the last arrival past the simulator's 86,400 s `end_time`, so only 4,370 of 4,590 requests arrived. Its rows remain in [summary.csv](summary.csv) for completeness.

Reproduce (from the repo root, Python 3.11, about 15 minutes; overloaded runs are the slow ones):

```bash
python -m tools.run_matrix --policies BufferedPull \
  --rates 0.025 0.05 0.075 0.1 0.125 0.15 0.2 0.3 --budgets 160 40 \
  --out .results/rate_check_replay
python -m tools.load_stats .results/rate_check_replay/runs/*/staging_events_0.csv
```
