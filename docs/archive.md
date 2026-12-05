# Issues

## Stock example environment

**2026-12-05 · Resolved for the stock run.** The default `python3` was 3.13.7 and `python3.11` was absent from `PATH`. The sandbox could not resolve PyPI, so dependency downloads used approved network access. A temporary CPython 3.11.18 environment at `/private/tmp/splitwise-stock-311` ran the stock script successfully with the pinned requirements. The system Python and repository requirements were left untouched.

## Stock TTFT ends at prefill completion

**2026-12-05 · Addressed for request tracing.** The stock TTFT metric records the first token generated on the prefill worker. The token task can also group multiple decode steps under one completion event, so that event's timestamp alone is too late for the first decode token. The node CSV now records the modeled end of the first decode step and the latency from request arrival. The existing TTFT field retains its stock definition.

## Decode profile extrapolation

**2026-12-05 · Open for experiment validation.** The BLOOM-176B A100 TP8 database interpolates token time on `prompt_size × batch_size`, with a minimum profiled value of 128. For a decode-only iteration, SplitwiseSim passes the number of active requests as `batch_tokens`. Decode batches in the staging setup are capped at 64, so these lookups extrapolate, including the smoke test's batch size of 1. The smoke test verifies topology and request completion. Decode timing needs validation before using this setup to draw quantitative conclusions.
