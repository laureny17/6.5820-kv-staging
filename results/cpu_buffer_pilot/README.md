# CPU buffer capacity pilot

Buffered pull and the decode-timed oracle replayed identical 100-request Mooncake traces at 32, 64, and 128 GiB CPU buffer capacity. All six runs completed and released every CPU reservation. Other settings stayed fixed at 160 GiB GPU KV, four decode slots, 25 GiB/s network, and 32 GiB/s PCIe.

| CPU capacity | Pull P50 (s) | Oracle P50 (s) | Oracle P99 reduction (s) | CPU wait, pull / oracle (request-s) |
|---:|---:|---:|---:|---:|
| 32 GiB | 32.58 | 26.99 | 7.66 | 3,078 / 2,496 |
| 64 GiB | 26.45 | 20.60 | 3.24 | 2,119 / 1,749 |
| 128 GiB | 27.20 | 21.91 | 2.34 | 1,483 / 1,149 |

CPU buffer wait measures time from prefill completion to network ingress start. In this setup, the equal-share network admits every eligible flow as soon as the CPU buffer can reserve its whole KV. Peak occupancy and reserved GiB·s are calculated from the CPU reservation log.

For both policies, 128 GiB reduced capacity wait but used roughly twice the reserved CPU memory-time of 64 GiB. The 64 GiB run had the lowest observed P50 and P99 under both policies. These are sample-level observations with decode timing calibration still open. [Full per-policy metrics](summary.csv)

To reproduce a trial from the repository root in Python 3.11:

```bash
buffer=32
policy=DecodeTimedOracle
output=".results/cpu_pilot_${buffer}_${policy}"
KV_STAGING_CPU_BUFFER_GIB="$buffer" KV_STAGING_GPU_KV_BUDGET_GIB=160 \
  KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
  bash scripts/run_kv_staging_smoke.sh trace.filename=mooncake_conv_100 \
  start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
