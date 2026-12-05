# Part 2 Mooncake smoke replay

This is a pipeline check of eager staging on the 100-request Mooncake sample. The 5-second SLO is an example threshold for validating the metrics. The experiment SLO and [decode timing calibration](../../docs/archive.md#decode-profile-extrapolation) remain open.

Run from the repository root in the project's Python 3.11 environment.

```bash
bash scripts/run_kv_staging_smoke.sh trace.filename=mooncake_conv_100 output_dir=.results/kv_part2_mooncake
python -m kvstage.metrics .results/kv_part2_mooncake/staging_events_0.csv --slo-seconds 5
```

- **Time to first decode token** is elapsed time from request arrival. Percentiles use requests with a first decode token. SLO attainment uses all arrived requests with more than one configured output token. An unfinished request without a first decode token counts as a miss for the chosen observation window.
- **Staged GPU GB·s** is the destination KV reservation, in decimal GB, integrated from page reservation at copy start until first decode admission or the run end. Growth headroom is a separate capacity commitment. This metric measures pre-admission reservations and excludes KV held by requests that have already begun decoding.
- **Decode-slot idle time** is unused slots multiplied by elapsed simulated time, integrated across decode workers from startup through the run end.
- **Copy wait time** is summed in request-seconds. Prefill completion to CPU KV arrival counts as KV-not-ready time. After CPU KV arrival, a request waits in FIFO until it reaches the head. Head-of-line contention counts once per instant in the order GPU pages, PCIe busy, then policy deferral. A slot-dependent policy can report `no_slot` as its deferral reason. Observation stops at copy start or run end.
