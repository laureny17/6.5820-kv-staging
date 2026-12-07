# Issues

## Stock example environment

**2026-12-05 · Resolved for the stock run.** The default `python3` was 3.13.7 and `python3.11` was absent from `PATH`. The sandbox could not resolve PyPI, so dependency downloads used approved network access. A temporary CPython 3.11.18 environment at `/private/tmp/splitwise-stock-311` ran the stock script successfully with the pinned requirements. The system Python and repository requirements were left untouched.

## Stock TTFT ends at prefill completion

**2026-12-05 · Addressed for request tracing.** The stock TTFT metric records the first token generated on the prefill worker. The token task can also group multiple decode steps under one completion event, so that event's timestamp alone is too late for the first decode token. The node CSV now records the modeled end of the first decode step and the latency from request arrival. The existing TTFT field retains its stock definition.

## Decode profile extrapolation

**2026-12-05 · Open for experiment validation.** The BLOOM-176B A100 TP8 database interpolates token time on `prompt_size × batch_size`, with a minimum profiled value of 128. For a decode-only iteration, SplitwiseSim passes the number of active requests as `batch_tokens`. Decode batches in the staging setup are capped at 64, so these lookups extrapolate, including the smoke test's batch size of 1. The smoke test verifies topology and request completion. Decode timing needs validation before using this setup to draw quantitative conclusions. A [batch-profile sensitivity pilot](../results/decode_timing_pilot/README.md) uses the measured 512-token context at several batch sizes. The high-budget oracle benefit persisted. Validation across actual decode contexts remains open.

## Staging capacity wake-ups

**2026-12-05 · Addressed for the staging scheduler.** Removed the 1 ms capacity retry. The 8 GiB CPU run and [16 GiB GPU run](../results/kv_gpu_pages/tight_budget_pages.csv) verified that blocked transfers start at the exact release timestamp. A request that cannot fit in either budget fails with a capacity error.

## Decode growth commitments

**2026-12-05 · Modeling choice.** The staging controller commits enough GPU pages for every copied request to reach the common generation cap, including requests waiting for a decode slot. This leaves growth capacity for active requests and can block a copy whose prompt pages alone would fit. The debug ledger reports headroom separately from occupied and staged pages. Use the same commitment rule across policies and account for it when interpreting early-copy opportunities.

## Rebased trace arrives at time zero

**2026-12-05 · Fixed.** The Mooncake converter rebases arrivals to time zero. The simulator executed those arrivals in its constructor before the configured workers existed, producing `No instances available`. Trace admission now runs after simulator startup. The eager path completed all 100 sample requests after the fix, and a regression test covers the startup ordering.

## Experiment end time and unfinished requests

**2026-12-05 · Fixed.** The event loop could run one event past the configured end time and omit other events tied at the boundary. It now processes events at the boundary and stops before later events. Empty completion summaries preserve unfinished-run reporting. A truncated Mooncake smoke run recorded six arrivals and zero completions at 0.1 seconds.

## Direct-push reservations and FIFO

**2026-12-05 · Addressed.** A page-blocked request can sit ahead of a later request that already owns a reservation. Enforcing strict FIFO in this case could prevent the reserved request from ever transferring and releasing its pages. The direct path allows an already-reserved request to pass the blocked head. Unreserved requests retain FIFO order.

## Tight-budget prefill backpressure

**2026-12-05 · Observed in the pilot.** Both 40 GiB runs temporarily blocked prefill workers on GPU memory while completed KV waited for CPU buffer capacity. All requests completed. Keep this coupling in view when interpreting the tight-budget wait breakdown.

## Prefill memory pressure at the fastest pilot rate

**2026-12-05 · Observed in the pilot.** The 2× arrival-rate run encountered prefill memory warnings even at the 160 GiB decode KV budget, with 78 of 100 requests unfinished at the last arrival. All 100 completed after draining. The provisional overloaded candidate is 1×.

## Prefill memory pressure at 8,192-token prompts

**2026-12-05 · Observed in the pilot.** Both policies logged prefill memory warnings with every prompt set to 8,192 tokens. No such warnings appeared at 2,048 tokens, and buffered pull logged one at 4,096. All runs drained. The long-prompt results include both prefill and transfer effects.

## Progressive prefill reservation model

The four-group approximation commits the full destination allocation before the first group's network ingress. This prevents a circular wait between reserved CPU space and unavailable GPU pages. The early reservation increases staged GPU memory-time and should be explicit when comparing with whole-request eager staging. Group-level events retain timing detail, and the whole-request wait breakdown is omitted for this path.

## Decode slot accounting and preemption

**2026-12-07 · Fixed.** Three problems affected runs with few decode slots. SplitwiseSim's starvation rule (`max_preemptions`) let a waiting request bump a running one. The controller's free-slot count ignored requests already copying or staged, so buffered pull could copy several requests for one slot. Decode-timed copying could target a slot that a staged request was going to take. The staging script now turns preemption off, and the controller counts staged requests against free slots and upcoming finishes. The main matrix, the arrival-rate check, and the four-slot pilots in `results/` were rerun after the fix.
