# Network and PCIe bandwidth pilot

The same 100 Mooncake requests ran with buffered pull and the decode-timed oracle at 160 GiB GPU KV capacity and four decode slots. Each trial changed only one bandwidth from the 25 GiB/s network and 32 GiB/s PCIe reference. Every run completed all 100 requests.

| Network (GiB/s) | PCIe (GiB/s) | Oracle P50 reduction (s) | Oracle P99 reduction (s) | Oracle change in staged GPU GB·s |
|---:|---:|---:|---:|---:|
| 25 | 32 | 4.10 | 7.11 | −2.46 |
| 12.5 | 32 | 3.59 | 8.12 | −13.85 |
| 50 | 32 | 3.93 | 9.30 | −7.00 |
| 25 | 16 | 8.09 | 21.56 | −4.99 |
| 25 | 64 | 1.31 | 4.47 | −11.37 |

The oracle's largest P50 and P99 reductions in this sweep came at 16 GiB/s PCIe. Buffered pull accumulated 67.4 request-seconds of head-of-line PCIe busy time there, compared with 15.8 at 64 GiB/s. Halving network bandwidth increased KV-not-ready time for both policies and reduced the oracle's median advantage from 4.10 s to 3.59 s. The middle network bandwidth produced a larger median gap than either extreme, so this pilot does not establish a monotonic network trend.

These results use the filtered sample and the existing extrapolated decode timing model. The [summary CSV](summary.csv) includes per-policy latencies, GPU memory-time, and wait durations.

To reproduce a trial, select a bandwidth pair and policy class from the CSV. Run from the repository root using Python 3.11.

```bash
network=25
pcie=16
policy=DecodeTimedOracle
output=".results/bandwidth_${network}_${pcie}_${policy}"
KV_STAGING_GENERATION_CAP=128 KV_STAGING_GPU_KV_BUDGET_GIB=160 KV_STAGING_NETWORK_BANDWIDTH_GIBPS="$network" \
  KV_STAGING_PCIE_BANDWIDTH_GIBPS="$pcie" KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
  bash scripts/run_kv_staging_smoke.sh trace.filename=mooncake_conv_100 \
  start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
