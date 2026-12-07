# CPU buffer capacity pilot

Buffered pull and the decode-timed oracle replayed identical 100-request Mooncake traces at 32, 64, and 128 GiB CPU buffer capacity. All six runs completed and released every CPU reservation. Other settings stayed fixed at 160 GiB GPU KV, four decode slots, 25 GiB/s network, and 32 GiB/s PCIe.

| CPU capacity | Pull P50 (s) | Oracle P50 (s) | Oracle P99 reduction (s) | CPU wait, pull / oracle (request-s) |
|---:|---:|---:|---:|---:|
| 32 GiB | 35.22 | 30.82 | 7.32 | 3,324 / 2,950 |
| 64 GiB | 32.14 | 28.04 | 7.11 | 2,679 / 2,278 |
| 128 GiB | 32.82 | 27.42 | 9.07 | 2,056 / 1,610 |

CPU buffer wait measures time from prefill completion to network ingress start. In this setup, the equal-share network admits every eligible flow as soon as the CPU buffer can reserve its whole KV. Peak occupancy and reserved GiB·s are calculated from the CPU reservation log.

For both policies, 128 GiB reduced capacity wait but used roughly twice the reserved CPU memory-time of 64 GiB. Buffered pull had its lowest observed P50 and P99 at 64 GiB, and the oracle had its lowest at 128 GiB, less than 1 s below its 64 GiB values. These are sample-level observations with decode timing calibration still open. [Full per-policy metrics](summary.csv)

To reproduce a trial from the repository root in Python 3.11:

```bash
buffer=32
policy=DecodeTimedOracle
output=".results/cpu_pilot_${buffer}_${policy}"
KV_STAGING_CPU_BUFFER_GIB="$buffer" KV_STAGING_GENERATION_CAP=128 KV_STAGING_GPU_KV_BUDGET_GIB=160 \
  KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
  bash scripts/run_kv_staging_smoke.sh trace.filename=mooncake_conv_100 \
  start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
