# Main experiment matrix

Every policy on the held-out replay trace (`traces/mooncake_conv_replay.csv`, 4,590 requests) at three load levels and two GPU KV budgets: 12 policies × 3 rates × 2 budgets = 72 runs. Every run completed all 4,590 requests. Setup otherwise matches the earlier pilots: four decode slots, 512-token output cap, 64 GiB CPU buffer, 25 GiB/s network, 32 GiB/s PCIe. Load levels come from the [arrival-rate check](../arrival_rate_replay/README.md): 0.05× (light), 0.125× (near saturation), 0.15× (overloaded).

[summary.csv](summary.csv) has every metric for every run. Figures are in [figures/](figures/).

## Median time to first decode token (s)

| Policy | 160 GiB light | 160 GiB near sat. | 160 GiB overloaded | 40 GiB light | 40 GiB near sat. | 40 GiB overloaded |
|---|---:|---:|---:|---:|---:|---:|
| Direct push | 2.7 | 21.8 | 268.9 | 18.4 | 4,819 | 6,059 |
| Buffered pull | 3.2 | 28.9 | 290.0 | 20.7 | 5,275 | 6,014 |
| Eager staged | 3.2 | 22.1 | 302.1 | 21.1 | 5,168 | 6,147 |
| Progressive prefill | 2.5 | 21.5 | 254.9 | 27.6 | 4,003 | 5,272 |
| Decode-timed (oracle) | 3.1 | 21.9 | 252.1 | 21.2 | 5,205 | 6,105 |
| Decode-timed (predicted, margin 0) | 3.1 | 27.0 | 285.3 | 21.5 | 5,095 | 6,154 |
| Decode-timed (predicted, margin 0.5) | 3.2 | 27.1 | 288.3 | 21.3 | 5,150 | 6,294 |
| Decode-timed (predicted, margin 1) | 3.2 | 26.4 | 283.8 | 20.9 | 5,114 | 6,096 |
| Pull + FIFO network | 3.1 | 28.7 | 297.9 | 24.7 | 5,421 | 6,145 |
| Pull + smallest-first network | 2.6 | 21.0 | 343.2 | 19.3 | 4,967 | 6,030 |
| Admission pull (oracle) | 3.3 | 32.5 | 300.2 | 23.9 | 5,245 | 6,286 |
| Admission pull (predicted) | 3.3 | 51.0 | 354.1 | 23.9 | 5,159 | 6,246 |

## Observations

- **With ample GPU memory near saturation (160 GiB, 0.125×), having the KV on the GPU before a slot opens helps.** Direct push (21.8 s), progressive prefill (21.5 s), eager staged (22.1 s), and the decode-timed oracle (21.9 s) all have medians about 24–26% below buffered pull (28.9 s), which leaves the slot empty during the copy.
- **The oracle gets that gain with far less GPU memory.** It matches eager staging's median near saturation with about 4% of the staged memory-time (35,410 vs 919,797 GB·s).
- **Prediction recovers a smaller part of the oracle's gain.** At 160 GiB near saturation the predicted policy gets 25–36% of the oracle's median improvement over pull, with no consistent trend across safety margins ([predictor.png](figures/predictor.png)).
- **At 40 GiB the system is memory-bound**, and the copy-timing policies sit within a few percent of buffered pull. The oracle has essentially no gain there, so the 40 GiB panels of predictor.png are empty. Progressive prefill has a lower median near saturation (4,003 s vs 5,275 s for pull), but the worst P99 of all policies (27,275 s vs 23,300 s).
- **Holding transfers back on the network does not pay off here.** Admission pull is slower than buffered pull near saturation and when overloaded at 160 GiB (near-saturation median 32.5 / 51.0 s vs 28.9 s). Smallest-first lowers the near-saturation median (21.0 s) but roughly doubles P99 (236 s vs 112 s), and its median is worse than pull's when overloaded (343 s vs 290 s). FIFO is close to equal sharing.
- **Small differences are not meaningful.** Each condition is one deterministic run; in overloaded runs, a slightly different decision reorders thousands of queued requests and moves results by a few percent in either direction. The predictor figure omits conditions where the oracle beats pull by less than 5%.
- The wait-time breakdown is not defined for progressive prefill, whose four KV groups wait on different resources at once, so it has no bar in [waits.png](figures/waits.png).

## Reproduce

From the repo root, Python 3.11, about 2 hours:

```bash
bash scripts/run_first_matrix.sh
```

Raw runs go to the git-ignored `.results/first_matrix/` (about 5 GB); the summary and figures here are copied from it.
