# Four-policy pilot matrix

The pilot ran 24 configurations on the same 100 Mooncake requests. It crossed four implemented policies with arrival multipliers of 0.25×, 0.60×, and 1× and GPU KV budgets of 40 and 160 GiB. Each paired run used the same request IDs and arrival times. All 2,400 request executions completed, and the CPU and GPU ledgers stayed within capacity and drained to zero. The runs used four decode slots, the stock timing model, and the previous checkpoint's bandwidths and generation cap.

| GPU KV | Arrival rate | Lowest P50 time to first decode token | Lowest P99 time to first decode token |
|---:|---:|---|---|
| 40 GiB | 0.25× | Direct push, 2.08 s | Staged policies within 0.01 s of 34.89 s |
| 40 GiB | 0.60× | Direct push, 55.46 s | Eager staged, 105.13 s |
| 40 GiB | 1× | Oracle, 86.57 s | Eager staged, 150.82 s |
| 160 GiB | 0.25× | Direct push, 1.51 s | Eager staged, 9.94 s |
| 160 GiB | 0.60× | Direct push, 5.17 s | Direct push, 12.29 s |
| 160 GiB | 1× | Direct push, 24.70 s | Direct push, 55.60 s |

At 160 GiB and 0.60×, the oracle had a lower P50 than eager staging (5.32 s vs 5.64 s) and a higher P99 (15.93 s vs 15.11 s), while using about a seventh of the staged GPU memory-time (775 vs 5,394 GB·s). At 160 GiB and 1×, eager staging beat the oracle on both latency metrics but used about 16 times the staged GPU memory-time (12,487 vs 778 GB·s). The oracle uses exact remaining lengths to time a copy for the next opening. It can lose to eager staging when earlier copies change which requests are ready and how resources are used later.

Direct push had the lowest median in five of six settings, with roughly 1.7–1.9 times the staged GPU memory-time of buffered pull at 40 GiB and 5–18 times at 160 GiB. For direct push, that metric includes unused destination pages reserved during prefill and transfer. At the tight budget and 0.60× arrival rate, direct push's lower median came with a P99 about 15 s higher than eager staging's.

This is the four-policy sample pilot. The 30-configuration matrix still needs the predicted policy, a held-out replay, and enough requests for a more stable P99. [Full per-policy metrics](summary.csv)

## Reproduce a run

Use the [arrival-rate pilot instructions](../arrival_rate_pilot/README.md) to create the scaled CSV at `.results/rate_pilot/trace_<rate>.csv`. Then select the policy, GPU budget, and rate from the summary CSV. Run from the repository root in Python 3.11.

```bash
budget=160
rate=0.6
policy=DecodeTimedOracle
output=".results/pilot_matrix/${budget}_${rate}_${policy}"
KV_STAGING_GENERATION_CAP=128 KV_STAGING_GPU_KV_BUDGET_GIB="$budget" KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
  bash scripts/run_kv_staging_smoke.sh trace.path=".results/rate_pilot/trace_$rate.csv" \
  performance_model=db start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
