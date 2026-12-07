# Arrival-rate check on the replay trace

Rechecks the arrival-rate pilot on the held-out replay trace (`traces/mooncake_conv_replay.csv`, 4,590 requests) at the 512-token output cap, before freezing the first matrix. Buffered pull replayed the same requests at eight arrival multipliers and both GPU KV budgets. Each multiplier divides every arrival timestamp, as in the [original pilot](../arrival_rate_pilot/README.md). Setup otherwise matches it: four decode slots, 64 GiB CPU buffer, 25 GiB/s network, 32 GiB/s PCIe.

**Chosen rates: 0.05× (light), 0.125× (near saturation), 0.15× (overloaded).** The labels describe the 160 GiB budget; both budgets use the same rates so they see identical traffic.

| GPU KV budget | Multiplier | Slot utilization during arrivals | In system at last arrival | Drain time (s) | First decode token P50 (s) | P99 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 160 GiB | 0.05× | 36.3% | 2 | 21 | 3.2 | 36.5 |
| 160 GiB | 0.075× | 54.4% | 2 | 21 | 3.5 | 40.4 |
| 160 GiB | 0.1× | 72.5% | 8 | 24 | 6.5 | 69.9 |
| 160 GiB | **0.125×** | **90.3%** | **23** | **88** | **28.9** | **111.8** |
| 160 GiB | 0.15× | 96.7% | 516 | 1,914 | 290.0 | 4,245.1 |
| 160 GiB | 0.2× | 97.1% | 1,502 | 5,624 | 1,871.8 | 9,873.5 |
| 160 GiB | 0.3× | 97.2% | 2,569 | 9,374 | 3,427.3 | 13,449.4 |
| 40 GiB | 0.05× | 36.3% | 2 | 21 | 20.7 | 185.9 |
| 40 GiB | 0.075× | 49.8% | 386 | 3,708 | 496.6 | 6,597.9 |
| 40 GiB | 0.1× | 50.8% | 1,414 | 11,207 | 3,343.1 | 18,529.3 |
| 40 GiB | 0.125× | 50.5% | 2,049 | 15,567 | 5,274.6 | 23,300.1 |
| 40 GiB | 0.15× | 52.3% | 2,401 | 18,492 | 6,014.0 | 26,145.0 |

Utilization is busy decode-slot time divided by available slot time from t = 0 to the last arrival. "In system" counts requests that had arrived but not completed at the last arrival. Drain time is the last completion minus the last arrival. All three come from [`tools/load_stats.py`](../../tools/load_stats.py).

Findings:

- The replay trace at the 512-token cap saturates far below the earlier candidates (0.25×, 0.6×, 1×, chosen on the 100-request sample at a 128-token cap). At 160 GiB, utilization rises steadily to 90.3% at 0.125× with a small backlog, then the system tips into overload at 0.15×.
- At 40 GiB the system is memory-bound: backlog explodes from 0.075× on while decode slots stay only about half busy. KV that cannot fit on the decode GPU backs up into the CPU buffer and then onto the prefill GPUs, which stall with hundreds of requests queued. This matches the prefill memory pressure seen in the earlier 40 GiB pilot.
- **0.025× is excluded.** Stretching arrivals 40× pushes the last arrival past the simulator's 86,400 s `end_time`, so only 4,370 of 4,590 requests arrived. Its rows remain in [summary.csv](summary.csv) for completeness.

Reproduce (from the repo root, Python 3.11, about 15 minutes; overloaded runs are the slow ones):

```bash
python -m tools.run_matrix --policies BufferedPull \
  --rates 0.025 0.05 0.075 0.1 0.125 0.15 0.2 0.3 --budgets 160 40 \
  --out .results/rate_check_replay
python -m tools.load_stats .results/rate_check_replay/runs/*/staging_events_0.csv
```
