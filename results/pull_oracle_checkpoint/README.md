# Buffered pull versus the decode-timed oracle

Both policies replayed the same 100 Mooncake requests at each GPU KV budget. All four runs completed every request within the CPU and GPU memory limits. The runs used four decode slots, a 64 GiB CPU buffer, a 25 GiB/s network, a 32 GiB/s PCIe engine, and a 128-output-token cap.

| GPU KV budget | Policy | First decode token P50 (s) | P99 (s) | Staged GPU GB·s |
|---:|---|---:|---:|---:|
| 40 GiB | Buffered pull | 87.89 | 153.01 | 767.72 |
| 40 GiB | Oracle | 86.57 | 150.93 | 768.92 |
| 160 GiB | Buffered pull | 32.14 | 66.37 | 780.89 |
| 160 GiB | Oracle | 28.04 | 59.25 | 778.44 |

At 40 GiB, the oracle's median was 1.32 s lower and its P99 was 2.08 s lower. In the oracle run, 60 distinct FIFO heads encountered page pressure, 42 encountered busy PCIe, and 5 were observed with KV still in transit. At 160 GiB, the oracle reduced the median by 4.10 s (12.7%) and P99 by 7.11 s (10.7%) with about the same staged GPU memory-time (2.46 GB·s, or 0.3%, less). In that run, no FIFO heads encountered page pressure, 96 encountered busy PCIe, and 9 were observed with KV still in transit. Counts can overlap across time and include only requests observed as the controller's head. The [summary CSV](summary.csv) also reports wait durations, with KV-not-ready time covering all requests from prefill completion through CPU arrival, including buffer backpressure.

The 40 GiB runs also experienced prefill memory pressure because requests held KV on their prefill workers while waiting for CPU buffer space. These are pilot results on a filtered 100-request sample. P99 is sensitive to individual requests, and [decode timing calibration](../../docs/archive.md#decode-profile-extrapolation) is still open.

```bash
for budget in 40 160; do
  for policy in BufferedPull DecodeTimedOracle; do
    output=".results/checkpoint_${budget}_${policy}"
    KV_STAGING_GENERATION_CAP=128 KV_STAGING_GPU_KV_BUDGET_GIB="$budget" KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
      bash scripts/run_kv_staging_smoke.sh trace.filename=mooncake_conv_100 \
      start_state.token.max_batch_size=4 "output_dir=$output"
    python -m kvstage.metrics "$output/staging_events_0.csv"
  done
done
```
