# Output-length variance pilot

Every run used the same 100 request IDs, arrivals, prompts, and 11,165 output tokens including prefill tokens. Both policies used 160 GiB GPU KV, four decode slots, and the normal network, PCIe, and CPU buffer settings. All runs completed.

| Output lengths | Standard deviation (tokens) | Oracle P50 reduction (s) | Oracle P99 reduction (s) | Extra staged GPU GB·s |
|---|---:|---:|---:|---:|
| Original capped | 36.73 | 5.86 | 3.24 | 104.68 |
| Nearly uniform | 0.48 | 2.72 | 2.34 | 97.20 |
| Mostly 2 or 128 tokens | 42.30 | 4.62 | 2.34 | 90.29 |

The synthetic lengths preserve the original capped rank order, assigning ties in trace order. The nearly uniform trace uses 111 or 112 tokens. The high-variance trace pushes lengths to 2 or 128 while preserving the total, with at most one intermediate length. The oracle improved the median in all three cases. Its median gain was largest on the original capped distribution, so higher variance alone did not predict a larger gain in this pilot. The synthetic cases also change the shape of the output-length distribution. [Full metrics](summary.csv)

To reproduce a synthetic case, run from the repo root in Python 3.11. Set `distribution` to `uniform` or `spread`. Use the unmodified sample from the [reference checkpoint](../pull_oracle_checkpoint/README.md) for the original case.

```bash
distribution=uniform
policy=DecodeTimedOracle
output=".results/output_variance_pilot/${distribution}_${policy}"
KV_STAGING_GPU_KV_BUDGET_GIB=160 KV_STAGING_COPY_POLICY="kvstage.policies.$policy" \
  bash scripts/run_kv_staging_smoke.sh trace.path="results/output_variance_pilot/$distribution.csv" \
  start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
