# Decode timing sensitivity pilot

The stock timing model fits step time on profiled prompt size multiplied by batch size, then queries it with the number of active decode requests. At one to four requests, all lookups extrapolate below the smallest profiled input of 128. The alternative `batch_profile` model interpolates median step times by **batch size** at a fixed **512-token prompt**. This is the only prompt size with multiple measured batch sizes for BLOOM-176B on A100 TP8 in the bundled table. The alternative keeps stock prefill timing and uses the same decode step estimates for execution and for the oracle.

| Active decode requests | Stock step time (ms) | 512-token batch profile (ms) |
|---:|---:|---:|
| 1 | 47.518 | 49.313 |
| 2 | 47.519 | 49.991 |
| 3 | 47.520 | 50.497 |
| 4 | 47.520 | 51.004 |

The 512-token profile measures batch sizes 1, 2, and 4 directly. The value at 3 is interpolated. The model does not represent how decode time changes with the actual context lengths in each Mooncake batch.

| GPU KV budget | Timing model | Pull P50 (s) | Oracle P50 (s) | Oracle P99 reduction (s) | Extra staged GPU GB·s |
|---:|---|---:|---:|---:|---:|
| 40 GiB | Stock | 87.65 | 87.65 | 0.34 | 1.25 |
| 40 GiB | Batch profile | 88.66 | 88.66 | 0.00 | 0.00 |
| 160 GiB | Stock | 26.45 | 20.60 | 3.24 | 104.68 |
| 160 GiB | Batch profile | 30.04 | 24.93 | 4.25 | 87.28 |

All runs completed the same 100 requests. The larger-budget median gain persisted under the alternative timing model, at 5.11 s versus 5.86 s with stock timing. At 40 GiB, the small stock P99 gain disappeared. These results test sensitivity to the profile choice. Hardware validation across context lengths remains open. [CSV results](summary.csv)

Run from the repository root in Python 3.11. Select either budget, either policy, and `db` or `batch_profile`.

```bash
budget=160
policy=DecodeTimedOracle
timing=batch_profile
output=".results/timing_pilot/${budget}_${timing}_${policy}"
KV_STAGING_GPU_KV_BUDGET_GIB="$budget" KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
  bash scripts/run_kv_staging_smoke.sh "performance_model=$timing" \
  trace.filename=mooncake_conv_100 start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
