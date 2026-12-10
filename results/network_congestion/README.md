# A congested network, and smallest-first without the tail penalty

Two questions. First: in our setup the link between prefill and decode is rarely busy, so network rules have little to decide. Do they matter once the link is the bottleneck? Second: smallest-first cut the median but roughly doubled P99. Can a starvation guard keep the median gain without hurting the slowest requests?

**Setup.** 7 network rules × 4 link speeds (25, 12.5, 6.25, 4 GiB/s) × 2 loads (160 GiB GPU budget, near saturation and overloaded) × 6 workloads = 336 runs, 33 minutes with 6 at a time. Every rule uses buffered pull's copy rule, so only the network behavior differs. The workloads are the five synthetic traces and the replay trace from [repeated_runs](../repeated_runs/README.md), and intervals are 95% over the five synthetic ones. Everything else matches the first matrix (64 GiB CPU buffer, 32 GiB/s PCIe, four decode slots).

The rules:
- **Equal sharing** (buffered pull, the baseline): every cache on the link gets the same share of bandwidth.
- **FIFO**: one cache at a time, oldest first.
- **Smallest-first**: the cache with the fewest bytes left gets the whole link.
- **Smallest-first with a guard** (new, `BufferedPullSmallestFirstAged@<seconds>`): like smallest-first, except a cache that has waited longer than the limit since prefill goes first, oldest first. If that cache doesn't fit in the CPU buffer yet, no new cache may start until it does. Without that hold, smaller caches keep taking each bit of freed buffer space and the large one never gets in. A first version without the hold barely helped (P99 325 → ~260 s on seed 0, against 151 s for equal sharing). Limits tested: 20, 40, 80, 160 s.

Files: [summary.csv](summary.csv), [stats.csv](stats.csv), [paired.csv](paired.csv), [congestion_sweep.png](congestion_sweep.png).

## How busy is the link?

From [`tools/link_stats.py`](../../tools/link_stats.py), equal sharing near saturation, averaged over the five synthetic workloads:

| Link speed | Share of time the link is busy | Caches on the link when busy | Caches waiting to start |
|---:|---:|---:|---:|
| 25 GiB/s (default) | 13% | 1.4 | 4.5 |
| 12.5 GiB/s | 26% | 1.5 | 4.8 |
| 6.25 GiB/s | 51% | 1.9 | 6.6 |
| 4 GiB/s | 79% | 2.5 | 27.2 |

At the default speed, the link is idle 87% of the time and usually carries one cache at a time. The caches that wait are waiting for CPU buffer space, not the link. Halving the speed doubles the busy time. At 4 GiB/s the link is the bottleneck.

## Results

![Change vs. equal sharing across link speeds, mean ± 95% CI over five workloads](congestion_sweep.png)

Change in median and P99 time to first decode token vs. equal sharing at the same link speed, averaged per workload, 95% interval shaded. The 20 s and 160 s guards are left off for readability; they're in the tables.

**Near saturation, median change vs. equal sharing:**

| Rule | 25 GiB/s | 12.5 | 6.25 | 4 |
|---|---:|---:|---:|---:|
| FIFO | +2% ± 1 | +1% ± 2 | −10% ± 4 | −48% ± 22 |
| Smallest-first | −24% ± 8 | −28% ± 7 | −46% ± 7 | −84% ± 12 |
| Guard 20 s | −6% ± 2 | −7% ± 1 | −14% ± 4 | −47% ± 24 |
| Guard 40 s | −14% ± 5 | −16% ± 4 | −27% ± 3 | −40% ± 25 |
| **Guard 80 s** | **−19% ± 7** | **−22% ± 5** | **−37% ± 6** | −45% ± 28 |
| Guard 160 s | −23% ± 8 | −26% ± 7 | −43% ± 7 | −52% ± 35 |

**Near saturation, P99 change vs. equal sharing:**

| Rule | 25 GiB/s | 12.5 | 6.25 | 4 |
|---|---:|---:|---:|---:|
| FIFO | 0% ± 2 | −1% ± 2 | −7% ± 7 | −50% ± 26 |
| Smallest-first | +114% ± 15 | +120% ± 28 | +129% ± 38 | +68% ± 87 |
| Guard 20 s | 0% ± 1 | −1% ± 2 | −7% ± 7 | −48% ± 29 |
| Guard 40 s | 0% ± 2 | −1% ± 2 | −7% ± 7 | −46% ± 28 |
| **Guard 80 s** | **+4% ± 8** | **+3% ± 7** | **−3% ± 10** | −42% ± 28 |
| Guard 160 s | +49% ± 25 | +47% ± 24 | +35% ± 29 | −30% ± 30 |

### 1. The guard removes smallest-first's tail penalty and keeps most of its median gain

With an 80 s limit at the default link speed, the median drops 19% ± 7, against 24% ± 8 for plain smallest-first. P99 changes by +4% ± 8, which can't be told apart from zero, against +114% ± 15 for smallest-first. The limit sets the trade-off. Shorter limits (20, 40 s) give up more of the median gain. Longer ones (160 s) start letting the tail grow again.

**On the real replay trace the 80 s limit leaves a small tail penalty.** The replay is burstier than the synthetic workloads, and there the 80 s guard cuts the median 21% but raises P99 16% (smallest-first: −27% / +111%). The 40 s guard is clean on both kinds of traffic: −14% ± 5 median and 0% ± 2 P99 on the synthetic workloads, −12% and −1% on the replay. So 40 s is the safe choice, and 80 s trades a little tail for more median gain on bursty traffic.

| Guard limit (25 GiB/s, near saturation) | Synthetic: median / P99 | Replay: median / P99 |
|---|---:|---:|
| 20 s | −6% ± 2 / 0% ± 2 | −2% / 0% |
| 40 s | −14% ± 5 / 0% ± 2 | −12% / −1% |
| 80 s | −19% ± 7 / +4% ± 8 | −21% / +16% |
| 160 s | −23% ± 8 / +49% ± 25 | −25% / +67% |
| no guard (smallest-first) | −24% ± 8 / +114% ± 15 | −27% / +111% |

The limits were picked after a pilot on seed 0, which is also one of the five workloads in the intervals. The full sweep covers four limits rather than tuning one, so the trade-off above doesn't depend on that pilot.

Split by cache size (seed 0, 25 GiB/s, [`tools/size_breakdown.py`](../../tools/size_breakdown.py)):

| Size group (median cache) | Smallest-first: median / P99 | Guard 80 s: median / P99 |
|---|---:|---:|
| Smallest 25% (3.4 GiB) | −32% / −48% | −28% / 0% |
| 25–50% (6.4 GiB) | −28% / −54% | −20% / −1% |
| 50–75% (15.3 GiB) | −24% / +14% | −13% / −2% |
| Largest 25% (24 GiB) | +8% / **+155%** | +15% / −2% |

Plain smallest-first makes the slowest large requests wait 2.5× as long (P99 151 → 386 s). With the guard, every group's P99 stays within 2% of equal sharing. Large requests still wait somewhat longer at the median (+15%), but no group is left behind.

### 2. Once the link is congested, equal sharing is the worst choice

At 4 GiB/s, equal sharing's median wait jumps to 141 s, against 22 s at the default speed, and every other rule beats it by a wide margin. Even plain FIFO cuts the median by 48% and P99 by 50%. Sharing the link equally slows every transfer down at once, so no cache finishes early. Sending one at a time lets each cache finish and move on. Smallest-first is best on the median (−84%), and the 20–80 s guards also cut P99 by 42–48%. At 6.25 GiB/s (link half busy) the same pattern starts: the 80 s guard cuts the median 37% ± 6 with no change in P99.

### 3. When the decode queue is overloaded, the network rule only matters on a slow link

Overloaded, every rule is within its interval of equal sharing at 25 and 12.5 GiB/s, because the decode-slot queue dominates. At 4 GiB/s, all of them cut the median by 17–28% and P99 by 15–18%.

## So what does this say about network scheduling?

The earlier result, that network rules barely matter, holds only because our link was mostly idle. Once the link or the CPU buffer is scarce, the order caches cross the network matters a lot (see also the [CPU buffer sweep](../cpu_buffer_sweep/README.md)). Equal sharing is a poor default under congestion. Smallest-first with a starvation guard gets most of smallest-first's median gain without making anyone wait much longer.

## Reproduce

From the repo root (Python 3.11, about 35 minutes with `--jobs 6`):

```bash
python -m tools.run_repeated --jobs 6 --out .results/congestion \
  --traces traces/synthetic/seed_{0,1,2,3,4}.csv traces/mooncake_conv_replay.csv -- \
  --policies BufferedPull BufferedPull+fifo BufferedPullSmallestFirst \
             BufferedPullSmallestFirstAged@20 BufferedPullSmallestFirstAged@40 \
             BufferedPullSmallestFirstAged@80 BufferedPullSmallestFirstAged@160 \
  --rates 0.125 0.15 --budgets 160 --network-bandwidths 25 12.5 6.25 4
python -m tools.aggregate_repeated .results/congestion/summary.csv --exclude mooncake_conv_replay
python -m tools.plot_repeated .results/congestion/paired.csv --sweep network_gibps --log-x \
  --xlabel "Network link (GiB/s)" \
  --leave-out BufferedPullSmallestFirstAged@20 BufferedPullSmallestFirstAged@160
python -m tools.link_stats .results/congestion/seed_0/runs/*net_160gib_0.125x_BufferedPull/staging_events_0.csv
python -m tools.size_breakdown \
  .results/congestion/seed_0/runs/25net_160gib_0.125x_BufferedPull/staging_events_0.csv \
  .results/congestion/seed_0/runs/25net_160gib_0.125x_BufferedPullSmallestFirstAged@80/staging_events_0.csv
```
