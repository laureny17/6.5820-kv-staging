# CPU buffer sweep: when does the network rule matter?

In the first matrix, admission-timed sending (hold a cache on the prefill GPU until a decode slot is about to open) was slower than plain buffered pull. Our guess was that early arrivals were cheap because the 64 GiB CPU buffer had plenty of room. If buffer space were scarce, an early arrival would block the next cache from getting in, and holding sends back might start to pay off. This sweep shrinks the buffer to test that.

**Setup.** 6 policies × 5 CPU buffer sizes (32, 40, 48, 64, 96 GiB) × 2 loads (160 GiB GPU budget, near saturation and overloaded) × 6 workloads = 360 runs, 65 minutes with 6 at a time. The workloads are the five synthetic traces and the replay trace from [repeated_runs](../repeated_runs/README.md), and the intervals are over the five synthetic ones. Everything else matches the first matrix. 32 GiB is the smallest buffer that works: each transfer reserves its whole cache in the buffer before it starts, and the largest cache is 30.6 GiB. At 32 GiB the buffer holds about two to three typical caches.

Files: [summary.csv](summary.csv), [stats.csv](stats.csv), [paired.csv](paired.csv), [buffer_sweep.png](buffer_sweep.png).

## Answer

**Holding sends back never pays off, even at the smallest buffer.** The admission-timed oracle's penalty does shrink as the buffer gets smaller, from +15% to +8% median at near saturation, but it stays above zero at every size. There is no crossover.

**The surprise is the network rule: smallest-first gets much better as the buffer shrinks.** Its median gain grows from −9% at 96 GiB to −49% at 32 GiB, while its P99 stays about double buffered pull's at every size. So network ordering does matter, when caches are queuing for buffer space.

![Change vs. buffered pull across CPU buffer sizes, mean ± 95% CI over five workloads](buffer_sweep.png)

Change in median and P99 time to first decode token vs. buffered pull at the same buffer size, averaged per workload, with the 95% interval shaded. The admission-timed predictor is left off because its interval is wide enough to hide the other lines (see the table below).

## Median change vs. buffered pull, near saturation (160 GiB)

| CPU buffer | Admission (oracle) | Admission (predicted) | Smallest-first | Decode-timed oracle | Eager staging |
|---:|---:|---:|---:|---:|---:|
| 32 GiB | +8% ± 6 | +115% ± 130 | **−49% ± 5** | −34% ± 6 | −39% ± 7 |
| 40 GiB | +10% ± 3 | +116% ± 128 | −44% ± 7 | −35% ± 7 | −37% ± 8 |
| 48 GiB | +14% ± 7 | +121% ± 131 | −36% ± 7 | −34% ± 6 | −35% ± 7 |
| 64 GiB | +15% ± 6 | +123% ± 131 | −24% ± 8 | −33% ± 6 | −34% ± 7 |
| 96 GiB | +14% ± 6 | +121% ± 128 | −9% ± 5 | −33% ± 6 | −34% ± 7 |

The predictor's interval is wide because one workload (seed 4) is far worse than the rest: 91–99 s median against 22–25 s for buffered pull. On the other four workloads it is 35–100% slower than pull. It loses at every buffer size either way.

Overloaded, both admission-timed versions are still slower at every size (oracle +7% to +13%, predicted +26% to +37%). Smallest-first is within its interval of zero, because at that load the decode-slot queue dominates everything else.

## Why holding sends back still loses

From the event logs, here is the average time a cache sits on the prefill GPU after prefill before it starts crossing the network ("KV not ready"), per request, near saturation:

| CPU buffer | Buffered pull | Smallest-first | Admission (oracle) | Admission (predicted) |
|---:|---:|---:|---:|---:|
| 32 GiB | 26.3 s | 22.5 s | 33.7 s | 59.3 s |
| 64 GiB | 18.4 s | 16.0 s | 33.0 s | 57.1 s |
| 96 GiB | 13.6 s | 11.8 s | 33.0 s | 57.1 s |

Shrinking the buffer makes buffered pull's caches wait longer for space, from 14 s to 26 s, which is why the gap narrows. The admission-timed rules hold every cache back on purpose, so they never fill the buffer, and their wait doesn't change with buffer size. Even at 32 GiB, the time pull loses to a full buffer (26 s) is less than what the oracle spends deliberately waiting (34 s). A buffer small enough to flip that would be smaller than the largest cache, which can't work in this design.

**Separating the two causes.** The oracle knows each request's exact length, so its leftover loss (+8% to +15%) isn't prediction error. It comes from the timing itself: releasing a cache only when a slot is about to open leaves too little time for the network transfer, and caches released together share the link. The predictor's extra loss on top of that (+90% ± 100 near saturation, +17% to +25% overloaded, relative to the oracle) is prediction error. Both stay positive at every buffer size.

## Why smallest-first gains as the buffer shrinks

When the buffer is large, nearly every finished cache gets buffer space right away, so the network rule has little to decide. When the buffer is small, finished caches queue for space, and the network rule picks which one goes next. Smallest-first picks the small ones. They fit sooner, cross the link faster, and their requests start decoding sooner, so the median drops a lot. Large caches keep getting passed over, which is why P99 roughly doubles at every buffer size (+90% to +118%). That tail penalty is what PR 3's starvation guard is meant to fix.

The copy policies (decode-timed oracle, eager staging) are almost unaffected by buffer size. Their gains vs. buffered pull stay within a few points of each other from 32 to 96 GiB.

## Reproduce

From the repo root (Python 3.11, about 65 minutes with `--jobs 6`):

```bash
python -m tools.run_repeated --jobs 6 --out .results/buffer_sweep \
  --traces traces/synthetic/seed_{0,1,2,3,4}.csv traces/mooncake_conv_replay.csv -- \
  --policies BufferedPull AdmissionPullOracle AdmissionPullPredicted BufferedPullSmallestFirst \
             EagerStaged DecodeTimedOracle \
  --rates 0.125 0.15 --budgets 160 --cpu-buffers 32 40 48 64 96
python -m tools.aggregate_repeated .results/buffer_sweep/summary.csv --exclude mooncake_conv_replay \
  --compare AdmissionPullPredicted:AdmissionPullOracle
python -m tools.plot_repeated .results/buffer_sweep/paired.csv --sweep cpu_buffer_gib \
  --xlabel "CPU buffer (GiB)" --leave-out AdmissionPullPredicted
```
