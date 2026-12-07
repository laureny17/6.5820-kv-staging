# Progressive prefill baseline

The simulator releases four equal-byte KV groups at 25%, 50%, 75%, and completion of the modeled prefill iteration. Each group uses the shared network and then the FIFO PCIe engine. Decode becomes eligible after all four copies complete. Active groups belonging to one request share that request's network bandwidth allocation.

This approximation reserves the request's full destination pages and growth headroom when its first group enters the network. Reserving them before admitting any group prevents the CPU buffer from filling with groups that have nowhere to copy. This early reservation is charged in staged GPU GB·s. CPU reservations cover individual groups and are released as each PCIe copy completes. The event log records network-ready and transfer timestamps for each group. The whole-request copy-wait breakdown is omitted because group transfers overlap.

| GPU KV | Eager P50 (s) | Progressive P50 (s) | Eager P99 (s) | Progressive P99 (s) | Progressive copies starting during prefill |
|---:|---:|---:|---:|---:|---:|
| 40 GiB | 348.03 | 380.99 | 676.07 | 730.44 | 1 / 100 |
| 160 GiB | 154.22 | 153.14 | 310.11 | 300.19 | 3 / 100 |

Each run completed the same 100 Mooncake requests at the current 512-token generation cap and four decode slots. Progressive prefill used more reserved GPU memory-time at both budgets under this full-reservation rule, though the difference at 160 GiB was under 1%. It was slower than eager staging at 40 GiB and slightly faster at 160 GiB. These results characterize this specific four-group approximation on the sample. They are separate from the 128-token pilot and the planned five-policy held-out matrix. [Full metrics](summary.csv) · [Three-request tight-buffer event log](tight_buffer_events.csv)

Run from the repository root in Python 3.11. Change `budget` or set `policy=EagerStaged` for the paired control.

```bash
budget=160
policy=ProgressivePrefill
output=".results/progressive_sample_${budget}_${policy}"
KV_STAGING_COPY_POLICY="kvstage.policies.$policy" KV_STAGING_GPU_KV_BUDGET_GIB="$budget" \
  KV_STAGING_GENERATION_CAP=512 bash scripts/run_kv_staging_smoke.sh \
  trace.filename=mooncake_conv_100 start_state.token.max_batch_size=4 "output_dir=$output"
python -m kvstage.metrics "$output/staging_events_0.csv"
```
