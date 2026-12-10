# Follow-up plan after the presentation

Feedback from the presentation raised two questions about the main results, and our network result only says what doesn't work. This plan covers three pull requests that address them. Each one has its own branch and can be reviewed on its own. PR 2 and PR 3 reuse PR 1's replicate tooling if it has merged, and fall back to the replay trace if not.

**Questions to answer**

1. Why is the decode-timed oracle (21.9 s) slightly slower than progressive prefill (21.5 s) at 160 GiB near saturation? Is that gap real?
2. Are 4,590 requests enough? Every configuration so far is one run of one stretch of traffic. Requests in a queue affect each other, so it is effectively one experiment, not 4,590 independent ones.
3. Can the network experiments show when a rule *helps*, not only that admission-timed sending doesn't?

**Shared rules**

- Keep the current replay results as they are. New results go in new folders under `results/`, with a README for each, like the existing pilots.
- Use the reference configuration unless an item says otherwise: four decode slots, 64 GiB CPU buffer, 25 GiB/s network, 32 GiB/s PCIe, 512-token cap.
- Time a single run before launching a sweep, and record the measured run time in the PR description.

## PR 1: Replicates and confidence intervals

Goal: report every key result as a mean with a 95% confidence interval across independent workloads, so we can say which gaps are real.

- [x] Add `tools/make_synthetic_traces.py`. Draw (prompt length, output length) pairs from the replay trace, keeping each pair together. Generate Poisson arrivals at the replay trace's mean arrival rate, so the existing multipliers keep their meaning. Write one trace per seed in the existing CSV format. Arguments: number of requests (default 4,590), seeds, output folder.
- [x] Tests: the same seed gives the same trace, different seeds give different traces, every (prompt, output) pair appears in the source trace, and the mean arrival rate matches within a few percent.
- [x] Recheck the load levels on the synthetic traces with `tools/load_stats.py`. Poisson arrivals are less bursty than the real trace, so 0.125× may no longer be near saturation (about 90% slot utilization at 160 GiB). If needed, pick the multipliers that reproduce about 36%, 90%, and 97% utilization, and record the choice.
- [x] Add a runner for repeated runs (`tools/run_repeated.py`, a wrapper around `tools/run_matrix.py`). It runs the same policy grid on each trace into `<out>/<trace name>/` and adds a `workload` column to one combined summary CSV.
- [x] Add `tools/aggregate_repeated.py`. For each policy and condition, report the mean and 95% confidence interval of median TTFDT, P99 TTFDT, and staged GPU memory-time. Also report paired differences, since every policy sees the same seeds: each policy vs. buffered pull, and the oracle vs. progressive prefill, push, and eager staging.
- [x] Scope, kept small enough to run in a few hours: buffered pull, eager staging, direct push, progressive prefill, decode-timed oracle, and decode-timed predicted at margins 0, 0.5, and 1. Conditions: all three loads at 160 GiB, plus near saturation at 40 GiB (we ran all three 40 GiB loads, 288 runs in 86 minutes). Start with 5 seeds and add more only if the intervals are too wide to separate the policies we compare.
- [x] Also run the original replay trace through the same aggregation, as the real-traffic data point next to the synthetic seeds.
- [x] Write `results/repeated_runs/README.md`. Include Table 1 with ± intervals. Say directly whether the oracle and progressive prefill are tied. Include the expected reason progressive prefill can be slightly faster: it overlaps the network transfer as well as the copy with prefill. Also say how stable P99 is across seeds.
- [x] Update the copy-policy figure to show intervals, or add a companion figure (`tools/plot_repeated.py` → `results/repeated_runs/copy_policies_ci.png`).

Done when: every headline number in the paper (24%, 26×, 25–36%) has a confidence interval, and question 1 has an answer backed by data.

## PR 2: When does delaying network sends pay off? (CPU buffer sweep)

Hypothesis: admission-timed sending lost because an early arrival only uses CPU buffer space, which was cheap at 64 GiB. If buffer space is scarce, an early arrival blocks the next cache from entering, so holding sends back should start to help. Either outcome is useful. A crossover supports the rule "only delay work when being early is expensive." No crossover means the loss comes from late arrivals, not buffer cost.

- [x] Constraint: a transfer reserves its whole cache in the buffer before it starts, and the largest replay cache is about 30.6 GiB. A buffer smaller than that would leave some requests unable to start. Sweep 32, 40, 48, 64, and 96 GiB. At 32 GiB the buffer holds about two typical caches. Set it with `KV_STAGING_CPU_BUFFER_GIB`, which the CPU buffer pilot already uses.
- [x] Add a `--cpu-buffers` option to the matrix runner, so the buffer size is a grid dimension and shows up as a column in the summary.
- [x] Policies: buffered pull (equal sharing), admission-timed oracle, admission-timed predicted, and smallest-first. Also run eager staging and the decode-timed oracle. Buffer size affects copy policies too, because eager staging empties the buffer immediately.
- [x] Conditions: 160 GiB at near saturation and overloaded. Use PR 1's seeds if available.
- [x] Report median and P99 TTFDT vs. buffer size, one line per policy, relative to buffered pull at the same buffer size. Include the time caches wait on the prefill GPU for buffer space, already measured as KV-not-ready time.
- [x] Separate the two possible causes of admission-timed sending's loss. Compare the oracle and predicted versions at each buffer size. The oracle has no prediction error, so its remaining gap comes from caches released together sharing the link.
- [x] Write `results/cpu_buffer_sweep/README.md` with the figure and a two-sentence conclusion: where the crossover is, or why there isn't one. (No crossover; smallest-first's median gain grows as the buffer shrinks instead.)

Done when: the network section can state, with data, the condition under which delaying sends helps or why it never does in this setup.

## PR 3: A congested network, and smallest-first without the tail penalty

Goal: with two prefill GPUs and a 25 GiB/s link, transfers rarely compete, so network rules have little to do. Make the link the bottleneck and test whether scheduling rules matter there. Then try to keep smallest-first's median gain without doubling P99.

- [x] Add a link-utilization metric from the existing `net_rate` events: the fraction of time the link is busy and the average number of active transfers. Report it for the current runs first, to confirm the link is rarely congested today.
- [x] Congestion sweep: lower `KV_STAGING_NETWORK_BANDWIDTH_GIBPS` to 12.5 and 6.25 GiB/s. Also added 4 GiB/s, where the link is busy 79% of the time. Skipped the optional 4-prefill-machine runs: with the same arrivals they add no network traffic, and lowering bandwidth already congests the link.
- [x] Policies: equal sharing, FIFO, smallest-first, and the new rule below, all with buffered pull for the copy, as before.
- [x] Add `BufferedPullSmallestFirstAged`, smallest-first with a starvation guard. A transfer that has waited longer than a threshold goes first, regardless of size. Keep the deadlock fix: only choose among transfers that can move. Make the threshold a parameter (seconds since prefill, `@20`/`@40`/`@80`/`@160`) and sweep a few values. Needed one addition: if the overdue cache doesn't fit in the CPU buffer, hold new caches back until it does.
- [x] Unit tests: with no transfer past the threshold, it behaves like smallest-first. A transfer past the threshold goes first. The buffer-full case does not deadlock (reuse the existing smallest-first tests).
- [x] Add `tools/size_breakdown.py`, which splits requests into size quartiles from a run's event log and reports each quartile's median and P99. This makes the presentation's per-quartile numbers reproducible from the repo.
- [x] Write `results/network_congestion/README.md`. Show median and P99 vs. link bandwidth for each rule, plus the median/P99 tradeoff across starvation-guard thresholds.

Done when: we can say whether network scheduling matters once the link is congested, and whether a starvation guard gives a better median/P99 tradeoff than plain smallest-first.

## After the three PRs

- [x] Update the paper. Add confidence intervals to Table 1 and the figures (PR 1), add the buffer sweep to Section 4.4 (PR 2), and add congestion results and the aged rule (PR 3). Update the abstract and conclusion if a network result is now positive.
- [x] Note in the limitations that the synthetic traces keep Mooncake's request sizes but not its burstiness.
