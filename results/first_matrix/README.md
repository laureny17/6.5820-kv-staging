# Main experiment matrix

Every policy on the held-out replay trace (`traces/mooncake_conv_replay.csv`, 4,590 requests) at three load levels and two GPU KV budgets: 12 policies × 3 rates × 2 budgets = 72 runs. Every run completed all 4,590 requests. Setup otherwise matches the earlier pilots: four decode slots, 512-token output cap, 64 GiB CPU buffer, 25 GiB/s network, 32 GiB/s PCIe. Load levels come from the [arrival-rate check](../arrival_rate_replay/README.md): 0.05× (light), 0.125× (near saturation), 0.15× (overloaded).

[summary.csv](summary.csv) has every metric for every run. Figures are in [figures/](figures/).

## Median time to first decode token (s)

| Policy | 160 GiB light | 160 GiB near sat. | 160 GiB overloaded | 40 GiB light | 40 GiB near sat. | 40 GiB overloaded |
|---|---:|---:|---:|---:|---:|---:|
| Direct push | 2.6 | 4.3 | 244.3 | 17.3 | 5,081 | 5,952 |
| Buffered pull | 3.1 | 19.2 | 246.6 | 21.2 | 5,112 | 6,185 |
| Eager staged | 3.0 | 6.1 | 241.2 | 21.1 | 5,158 | 6,166 |
| Progressive prefill | 2.4 | 5.6 | 215.0 | 27.3 | 3,243 | 5,147 |
| Decode-timed (oracle) | 3.1 | 11.1 | 243.8 | 19.9 | 5,138 | 6,106 |
| Decode-timed (predicted, margin 0) | 3.1 | 15.8 | 243.9 | 21.3 | 5,210 | 6,157 |
| Decode-timed (predicted, margin 0.5) | 3.1 | 14.9 | 241.6 | 20.3 | 5,366 | 6,303 |
| Decode-timed (predicted, margin 1) | 3.1 | 14.4 | 245.4 | 20.9 | 5,069 | 6,036 |
| Pull + FIFO network | 3.1 | 19.7 | 253.2 | 23.9 | 5,334 | 6,542 |
| Pull + smallest-first network | 2.6 | 15.8 | 209.2 | 19.2 | 5,050 | 5,935 |
| Admission pull (oracle) | 3.3 | 31.2 | 274.3 | 24.3 | 5,071 | 6,294 |
| Admission pull (predicted) | 3.3 | 48.2 | 360.8 | 24.0 | 5,102 | 6,138 |

## Observations

- **With ample GPU memory near saturation (160 GiB, 0.125×), copying early wins.** Direct push (4.3 s), progressive prefill (5.6 s), and eager staged (6.1 s) are 3–4× faster than buffered pull (19.2 s) and beat the decode-timed oracle (11.1 s). The oracle bounds decode-timed copying only, not policies that copy before a slot is free.
- **Prediction recovers a meaningful part of the oracle's gain where there is one.** At 160 GiB near saturation the predicted policy gets 40–60% of the oracle's median improvement over pull, rising with the safety margin ([predictor.png](figures/predictor.png)).
- **At 40 GiB the system is memory-bound**, and most policies sit within a few percent of each other in the thousands of seconds. Progressive prefill is the exception near saturation (3,243 s vs 5,112 s for pull), but its P99 is the worst of all policies (27,549 s vs 23,629 s).
- **Holding transfers back on the network does not pay off here.** Admission pull is slower than buffered pull near saturation and when overloaded at 160 GiB (median 31.2 / 48.2 s vs 19.2 s). Smallest-first lowers medians modestly (209 s vs 247 s at 160 GiB overloaded) but roughly doubles P99 near saturation (198 s vs 98 s). FIFO is close to equal sharing.
- **Small differences are not meaningful.** Each condition is one deterministic run; in overloaded runs, a slightly different decision reorders thousands of queued requests and moves results by a few percent in either direction. The predictor figure omits conditions where the oracle beats pull by less than 5%.
- The wait-time breakdown is not defined for progressive prefill, whose four KV groups wait on different resources at once, so it has no bar in [waits.png](figures/waits.png).

## Reproduce

From the repo root, Python 3.11, about 2 hours:

```bash
bash scripts/run_first_matrix.sh
```

Raw runs go to the git-ignored `.results/first_matrix/` (about 5 GB); the summary and figures here are copied from it.
