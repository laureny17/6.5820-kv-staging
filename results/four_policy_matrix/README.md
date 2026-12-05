# Four-policy pilot matrix

The pilot ran 24 configurations on the same 100 Mooncake requests. It crossed four implemented policies with arrival multipliers of 0.25×, 0.60×, and 1× and GPU KV budgets of 40 and 160 GiB. Each paired run used the same request IDs and arrival times. All 2,400 request executions completed, and the CPU and GPU ledgers stayed within capacity and drained to zero. The runs used four decode slots, the stock timing model, and the previous checkpoint's bandwidths and generation cap.

| GPU KV | Arrival rate | Lowest P50 time to first decode token | Lowest P99 time to first decode token |
|---:|---:|---|---|
| 40 GiB | 0.25× | Direct push, 2.03 s | Staged policies within 0.01 s of 34.89 s |
| 40 GiB | 0.60× | Direct push, 45.74 s | Oracle, 104.57 s |
| 40 GiB | 1× | Direct push, 85.96 s | Eager staged, 150.68 s |
| 160 GiB | 0.25× | Direct push, 1.54 s | Direct push, 6.65 s |
| 160 GiB | 0.60× | Direct push, 1.97 s | Eager staged, 9.93 s |
| 160 GiB | 1× | Oracle, 20.60 s | Direct push, 49.03 s |

At 160 GiB and 0.60×, eager staging beat the oracle on both P50 and P99, while using about 47 more staged GPU GB·s. At 160 GiB and 1×, the oracle improved both latency metrics over eager staging and used about 34 fewer staged GPU GB·s. The oracle uses exact remaining lengths to time a copy for the next opening. It can lose to eager staging when earlier copies change which requests are ready and how resources are used later.

Direct push had the lowest median in five of six settings, with roughly 1.6–3.9 times the staged GPU memory-time of buffered pull. For direct push, that metric includes unused destination pages reserved during prefill and transfer. At the tight budget and 0.60× arrival rate, direct push's lower median came with a P99 about 22 s higher than the oracle's.

This is the four-policy sample pilot. The 30-configuration matrix still needs the predicted policy, a held-out replay, and enough requests for a more stable P99. [Full per-policy metrics](summary.csv)

## Reproduce a run

Use the [arrival-rate pilot instructions](../arrival_rate_pilot/README.md) to create the scaled CSV at `.results/rate_pilot/trace_<rate>.csv`. Then select the policy, GPU budget, and rate from the summary CSV. Run from the repository root in Python 3.11.

```bash
budget=160
rate=0.6
policy=DecodeTimedOracle
output=".results/pilot_matrix/${budget}_${rate}_${policy}"
KV_STAGING_GPU_KV_BUDGET_GIB="$budget" KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
  bash scripts/run_kv_staging_smoke.sh trace.path=".results/rate_pilot/trace_$rate.csv" \
  performance_model=db start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
