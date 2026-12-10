# Repeated runs with confidence intervals

Every result in the first matrix came from one run of one stretch of traffic (the replay trace). Requests in a queue affect each other, so that is effectively one experiment, not 4,590 independent ones. To find out which differences are real, we reran the copy-policy experiments on five more workloads. We then report each number as a mean across workloads with a 95% confidence interval.

**Workloads.** Five synthetic traces (`traces/synthetic/seed_0..4.csv`, made by [`tools/make_synthetic_traces.py`](../../tools/make_synthetic_traces.py)). Each has 4,590 requests. A request's (prompt length, output length) pair is drawn from the replay trace with the pair kept together, and arrivals are random (Poisson) at the replay trace's average rate. So each workload has the same mix of request sizes as the real traffic, in a different order and with different timing. The replay trace itself was also run, and appears below as the "real traffic" column. It is left out of the intervals because it is not a random draw like the others.

**Experiments.** 8 copy policies × 6 conditions (160 and 40 GiB GPU KV budget × light, near-saturation and overloaded load) × 6 workloads = 288 runs, 86 minutes with 6 runs at a time on a laptop. A second pass added the 5 network rules (FIFO, smallest-first, smallest-first with an 80 s starvation guard, admission-timed oracle and predicted) at the same conditions and workloads: 180 more runs, 36 minutes. The setup otherwise matches the first matrix: four decode slots, 64 GiB CPU buffer, 25 GiB/s network, 32 GiB/s PCIe, 512-token cap.

Files: [summary.csv](summary.csv) (one row per run), [stats.csv](stats.csv) (mean ± interval per policy and condition), [paired.csv](paired.csv) (per-workload % change between two policies, averaged), [copy_policies_ci.png](copy_policies_ci.png), [network_rules_ci.png](network_rules_ci.png).

## Do the load levels still mean the same thing?

The synthetic traces are less bursty than the real one, so we first checked that each arrival multiplier still produces the same decode-slot utilization (buffered pull, 160 GiB, from [`tools/load_stats.py`](../../tools/load_stats.py)):

| Multiplier | Seed 0 | Seed 1 | Replay |
|---:|---:|---:|---:|
| 0.05× (light) | 36.3% | 36.2% | 36.3% |
| 0.075× | 54.5% | 54.3% | 54.4% |
| 0.1× | 72.5% | 72.3% | 72.5% |
| 0.125× (near saturation) | 90.4% | 90.2% | 90.3% |
| 0.15× (overloaded) | 97.0% | 97.1% | 96.7% |

Utilization matches to within half a point, so the multipliers keep their labels. Waits are shorter on the synthetic traces because arrivals come in fewer clumps. At near saturation, buffered pull's median is 22.4 s and 20.5 s on seeds 0 and 1, against 28.9 s on the replay.

## Table 1 with intervals (160 GiB, near saturation)

Mean ± 95% confidence interval across the five synthetic workloads. The replay column is the single real-traffic run, the same numbers as the paper.

| Policy | Median (s) | P99 (s) | Staged GPU memory-time (GB·s) | Replay median / P99 (s) |
|---|---:|---:|---:|---:|
| Buffered pull | 22.0 ± 3.5 | 128 ± 26 | 36,179 ± 405 | 28.9 / 111.8 |
| Eager staging | 14.5 ± 1.0 | 98 ± 16 | 745,055 ± 21,957 | 22.1 / 102.4 |
| Direct push | 14.0 ± 1.0 | 101 ± 23 | 791,719 ± 20,926 | 21.8 / 101.5 |
| Progressive prefill | 13.8 ± 1.1 | 97 ± 16 | 776,390 ± 22,981 | 21.5 / 100.0 |
| Decode-timed (oracle) | 14.7 ± 1.1 | 101 ± 16 | 35,669 ± 364 | 21.9 / 102.3 |
| Decode-timed (predicted, margin 0) | 20.0 ± 2.8 | 121 ± 22 | 36,118 ± 398 | 27.0 / 108.9 |
| Decode-timed (predicted, margin 0.5) | 19.7 ± 2.7 | 121 ± 21 | 38,306 ± 340 | 27.1 / 110.3 |
| Decode-timed (predicted, margin 1) | 19.6 ± 2.7 | 120 ± 22 | 40,815 ± 371 | 26.4 / 108.5 |

The raw intervals are wide because some workloads are simply busier than others, and that moves every policy up or down together. Comparisons between policies use **paired differences** instead: each policy is compared with buffered pull *on the same workload*, and those per-workload changes are averaged. That removes the workload-to-workload swing and gives much tighter intervals.

## The paper's headline numbers

| Claim in the paper (replay only) | Five synthetic workloads | Holds? |
|---|---|---|
| Oracle cuts median wait 24% vs. buffered pull | 33% ± 6% (7.3 ± 2.5 s) | Yes, and slightly larger |
| Eager staging uses 26× the oracle's GPU memory-time | 21× ± 0.6 (push 22×, progressive 22×) | Yes, about 20×+ |
| Predictor recovers 25–36% of the oracle's gain | 28% ± 6, 31% ± 7, 33% ± 7 (margins 0, 0.5, 1) | Yes |

The oracle's percentage gain is bigger on the synthetic traces because their waits are shorter overall, while the time saved is about the same as on the replay (7.3 s vs. 7.0 s).

## Is the oracle tied with progressive prefill?

**No. Progressive prefill is reliably a little faster.** On the paper's replay run the oracle was 2% slower (21.9 vs. 21.5 s). Across the five synthetic workloads it is 6.3% ± 1.6% slower (0.86 ± 0.21 s), and progressive prefill wins on all six workloads, replay included. The interval does not include zero, so the gap is real, if small. It also costs progressive prefill 22 times the GPU memory-time.

The oracle is effectively tied with eager staging (1.5% ± 2.1% slower). Eager staging copies every cache into the GPU as early as possible, so a tie means the oracle's copy *timing* already captures all the benefit early copying can give. What the oracle can't do is make the cache reach the decode GPU any sooner after prefill finishes.

Why progressive prefill gets there sooner: it sends the cache in four groups *while prefill is still running*, so most of the network transfer and copy overlap with prefill. Direct push skips the CPU buffer, which saves the second hop. The oracle and eager staging wait for prefill to finish and then send the whole cache through the CPU buffer. From the event logs (median per request, averaged over the five workloads):

| Policy | Prefill end → cache in decode GPU | Decode-slot time lost per request* |
|---|---:|---:|
| Buffered pull | 21.4 s (waits for a slot first) | 0.52 s |
| Decode-timed (oracle) | 14.1 s (copied just before its slot frees) | 0.22 s |
| Eager staging | 1.4 s | 0.19 s |
| Direct push | 0.6 s | 0.11 s |
| Progressive prefill | 0.4 s | 0.07 s |

\*Total time a decode slot sat empty while some request that had finished prefill was still waiting for its cache, divided by the number of requests.

Almost all of a request's wait is for a decode slot (prefill takes 0.4 s, and there is no queue before it). When a slot frees and the next request in line has only just finished prefill, its cache is still on the way. Every policy that waits for prefill to finish leaves the slot empty for that ~1 s. Those small gaps add up across thousands of handoffs, and they push everyone behind them back too. Progressive prefill shrinks the gap the most, which is where its extra 6% comes from. So the remaining difference comes from **how fast the cache travels after prefill**, not from **when we decide to copy it**, which is the question the copy policies answer.

## How stable are the other results?

- **Copy timing only matters when decode slots are the bottleneck.** At 40 GiB, the memory budget is the bottleneck. Every decode-timed and eager variant is within its interval of buffered pull at all three loads (grey cells in the figure). Direct push still helps at light load, but by an amount that depends heavily on the traffic: −84% ± 2% on the synthetic workloads, −12% on the replay. Under buffered pull, most light-load waiting at 40 GiB happens before a cache reaches the CPU buffer (33,000 request-seconds of "KV not ready" time on seed 0, against 2,500 for push, which skips the buffer). The bursty replay also queues requests behind ones waiting for GPU memory, which push can't avoid.
- **Progressive prefill's 40 GiB light-load penalty is real:** +38% ± 3% median. Its P99 is also worse at 40 GiB near saturation and overloaded (+18% ± 2%, +12% ± 1%).
- **P99 is noisier than the median but the comparisons hold.** Raw P99 at near saturation varies about ±20% between workloads (buffered pull 128 ± 26 s). The paired P99 changes are still clearly separated from zero for the oracle (−21% ± 9%), eager staging (−23% ± 9%), and the predictor (−5% to −6% ± 3%).
- **Overloaded runs vary the most between workloads.** Buffered pull's median ranges from 531 s to 978 s across workloads at 160 GiB overloaded (742 ± 216 s). Paired changes are still informative: oracle −25% ± 8%, progressive prefill −59% ± 11%.

![Change vs. buffered pull, mean ± 95% CI across five workloads](copy_policies_ci.png)

Each cell is the average per-workload change vs. buffered pull ± the 95% interval. Blue cells are reliably faster, mauve reliably slower, grey can't be told apart from buffered pull.

## Network rules at every condition

Change vs. equal sharing (buffered pull), mean ± 95% interval over the five synthetic workloads, with the replay in parentheses. Every rule uses buffered pull's copy rule.

| Rule | 160 GiB light | 160 GiB near sat. | 160 GiB overloaded |
|---|---:|---:|---:|
| FIFO, median | +3% ± <1 (−1%) | +2% ± 1 (−1%) | +3% ± 5 (+3%) |
| Smallest-first, median | −1% ± <1 (−18%) | −24% ± 8 (−27%) | +5% ± 15 (+18%) |
| Smallest-first, P99 | 0% ± <1 (−1%) | +114% ± 15 (+111%) | +5% ± 6 (−8%) |
| Guard 80 s, median | −1% ± <1 (−18%) | −19% ± 7 (−21%) | +9% ± 12 (+3%) |
| Guard 80 s, P99 | 0% ± <1 (−1%) | +4% ± 8 (+16%) | −2% ± 2 (−6%) |
| Admission (oracle), median | +1% ± <1 (+3%) | +15% ± 6 (+12%) | +13% ± 9 (+4%) |
| Admission (predicted), median | +1% ± <1 (+3%) | +123% ± 131 (+76%) | +34% ± 10 (+22%) |

- **Admission-timed sending is slower than equal sharing in every case where it is distinguishable,** and it saves no staged GPU memory (within 0.1%). The predicted version's near-saturation interval is wide because seed 4 is far worse than the rest. It is still slower on all six workloads.
- **Smallest-first's light-load gain is a burstiness effect.** On the replay it cuts the light-load median 18%, but on the smoother synthetic workloads only 1%. Its overloaded-median penalty on the replay (+18%) is not distinguishable from zero across workloads (+5% ± 15).
- **At 40 GiB, network rules make little reliable difference.** On the synthetic workloads every rule is within 5% of equal sharing at all three loads. The replay varies more, from −7% to +19% at light load (FIFO +19%, admission +15%) and up to +8% for the 80 s guard at the higher loads. GPU memory, not the network, limits latency there, so these single-run swings shouldn't be read as effects of the rule.

See [network_congestion](../network_congestion/README.md) for what happens when the link itself is the bottleneck.

## Reproduce

From the repo root (Python 3.11). The runs take about 90 minutes with `--jobs 6`, and a rerun skips finished runs.

```bash
python -m tools.make_synthetic_traces          # writes traces/synthetic/seed_0..4.csv (already committed)
python -m tools.run_repeated --jobs 6 --out .results/repeated \
  --traces traces/synthetic/seed_{0,1,2,3,4}.csv traces/mooncake_conv_replay.csv -- \
  --policies BufferedPull EagerStaged DirectPush ProgressivePrefill DecodeTimedOracle \
             DecodeTimedPredicted@0 DecodeTimedPredicted@0.5 DecodeTimedPredicted@1 \
             BufferedPull+fifo BufferedPullSmallestFirst BufferedPullSmallestFirstAged@80 \
             AdmissionPullOracle AdmissionPullPredicted \
  --rates 0.05 0.125 0.15 --budgets 160 40
python -m tools.aggregate_repeated .results/repeated/summary.csv --exclude mooncake_conv_replay \
  --compare DecodeTimedOracle:ProgressivePrefill --compare DecodeTimedOracle:DirectPush \
  --compare DecodeTimedOracle:EagerStaged --compare AdmissionPullPredicted:AdmissionPullOracle
python -m tools.plot_repeated .results/repeated/paired.csv --out copy_policies_ci.png \
  --leave-out BufferedPull+fifo BufferedPullSmallestFirst BufferedPullSmallestFirstAged@80 \
              AdmissionPullOracle AdmissionPullPredicted
python -m tools.plot_repeated .results/repeated/paired.csv --out network_rules_ci.png \
  --leave-out EagerStaged DirectPush ProgressivePrefill DecodeTimedOracle \
              DecodeTimedPredicted@0 DecodeTimedPredicted@0.5 DecodeTimedPredicted@1
```

The load check ran buffered pull on two seeds, then `tools/load_stats.py` on each run:

```bash
for k in 0 1; do
  python -m tools.run_matrix --trace traces/synthetic/seed_$k.csv --policies BufferedPull \
    --rates 0.05 0.075 0.1 0.125 0.15 --budgets 160 --out .results/rate_check_synthetic/seed_$k
done
python -m tools.load_stats .results/rate_check_synthetic/seed_*/runs/*/staging_events_0.csv
```
