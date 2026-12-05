# Buffered pull versus the decode-timed oracle

Both policies replayed the same 100 Mooncake requests at each GPU KV budget. All four runs completed every request within the CPU and GPU memory limits. The runs used four decode slots, a 64 GiB CPU buffer, a 25 GiB/s network, a 32 GiB/s PCIe engine, and a 128-output-token cap.

| GPU KV budget | Policy | First decode token P50 (s) | P99 (s) | Staged GPU GB·s |
|---:|---|---:|---:|---:|
| 40 GiB | Buffered pull | 87.65 | 151.93 | 773.15 |
| 40 GiB | Oracle | 87.65 | 151.58 | 774.40 |
| 160 GiB | Buffered pull | 26.45 | 56.74 | 940.45 |
| 160 GiB | Oracle | 20.60 | 53.50 | 1,045.13 |

At 40 GiB, the median was unchanged and the oracle's P99 was 0.34 s lower. In the oracle run, 60 distinct FIFO heads encountered page pressure, 41 encountered busy PCIe, and 5 were observed with KV still in transit. At 160 GiB, the oracle reduced the median by 5.86 s (22.1%) and P99 by 3.24 s (5.7%) while adding 104.68 staged GPU GB·s (11.1%). In that run, 22 FIFO heads encountered page pressure, 75 encountered busy PCIe, and 16 were observed with KV still in transit. Counts can overlap across time and include only requests observed as the controller's head. The [summary CSV](summary.csv) also reports wait durations, with KV-not-ready time covering all requests from prefill completion through CPU arrival, including buffer backpressure.

The 40 GiB runs also experienced prefill memory pressure because requests held KV on their prefill workers while waiting for CPU buffer space. These are pilot results on a filtered 100-request sample. P99 is sensitive to individual requests, and [decode timing calibration](../../docs/archive.md#decode-profile-extrapolation) is still open.

```bash
for budget in 40 160; do
  for policy in BufferedPull DecodeTimedOracle; do
    output=".results/checkpoint_${budget}_${policy}"
    KV_STAGING_GPU_KV_BUDGET_GIB="$budget" KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
      bash scripts/run_kv_staging_smoke.sh trace.filename=mooncake_conv_100 \
      start_state.token.max_batch_size=4 "output_dir=$output"
    python -m kvstage.metrics "$output/staging_events_0.csv"
  done
done
```
