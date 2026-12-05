# Project digest

**2026-12-05. Part 2 is complete.** Two H100 prefill workers feed one A100 decode worker through a shared weighted network, bounded CPU buffer, and FIFO PCIe engine. GPU KV pages, growth headroom, and decode slots are tracked separately. Eager staging uses the shared controller contract. The [100-request Mooncake smoke replay](../results/kv_part2_mooncake/README.md) completed every request and verified the common event log and metrics. Raw output is written under git-ignored `.results/`.

**Part 3.** The SplitwiseSim core lives in `splitwise_sim/` and the project extensions live in `kvstage/`. The `run.py` entry point and smoke script keep their existing commands. Lauren's DirectPush policy drives prefill-time reservation and direct network transfers. Her production oracle passed the 60–100 ms and 100–140 ms simulator cases, and buffered pull passed the tight-pages case. Each policy also completed all 100 requests in a four-slot Mooncake smoke run. Predicted timing and decode profile calibration remain open. Progressive prefill timing depends on whether it is included in the final comparison.

Use [the proposal](proposal.txt) first and [the feedback](feedback.txt) second. The [derived tasks](task_list.txt) and [progress checklist](progress_checklist.md) track implementation. Record issues in [the archive](archive.md).

**Part 4 checkpoint.** The [40 and 160 GiB pilot](../results/pull_oracle_checkpoint/README.md) is complete. The oracle had little effect at 40 GiB. At 160 GiB, it reduced median time to first decode token by 22.1% and increased staged GPU GB·s by 11.1%. All four runs completed. Decode calibration and the held-out replay remain open before the full experiment matrix.

**Arrival-rate pilot.** All eight buffered-pull runs completed. At 160 GiB and four decode slots, 0.25×, 0.60×, and 1× were light, near saturation, and overloaded on the sample. Recheck these candidates on the held-out workload before running the full matrix. [Pilot results](../results/arrival_rate_pilot/README.md)

**Rate pilot across budgets.** All three rates drained at 40 GiB. The 0.60× run left 55 requests in the system at last arrival, compared with 13 at 160 GiB. Keep identical provisional rates to expose the difference in memory pressure. [Budget comparison](../results/arrival_rate_pilot/budget_check.csv)

**Bandwidth pilot.** The independent network and PCIe sweeps are complete on the 100-request sample. All runs completed. The oracle's largest P50 and P99 reductions were 6.50 s and 8.24 s at 16 GiB/s PCIe, with 115.59 additional staged GPU GB·s. [Bandwidth results](../results/bandwidth_pilot/README.md)

**CPU buffer pilot.** All six runs at 32, 64, and 128 GiB drained without exceeding CPU capacity. The 128 GiB buffer reduced time waiting for CPU space and roughly doubled reserved CPU GiB·s versus 64 GiB. Both policies recorded their lowest sample P50/P99 at 64 GiB. [CPU buffer results](../results/cpu_buffer_pilot/README.md)

**Prompt-length pilot.** The oracle improved first-decode latency at all three fixed prompt lengths. At 8,192 tokens it lowered P50 by 5.96 s, P99 by 11.13 s, and staged GPU memory-time by 65.19 GB·s. Both policies encountered prefill memory pressure in that case. [Prompt-length results](../results/prompt_length_pilot/README.md)

**Output-length variance pilot.** All six runs completed with the same 11,165 output tokens. Oracle P50 gains were 2.72 s for nearly uniform lengths, 5.86 s for original capped lengths, and 4.62 s for the more variable mix. [Variance results](../results/output_variance_pilot/README.md)

**Decode timing sensitivity.** The optional 512-token batch profile preserved a 5.11 s oracle P50 gain at 160 GiB and eliminated the small 40 GiB P99 gain. The stock model remains the default. Actual-context hardware validation is still open. [Timing results](../results/decode_timing_pilot/README.md)

**Four-policy matrix pilot.** All 24 configurations completed on the sample. At 160 GiB, eager staging beat the oracle on P50 and P99 at 0.60×, while the oracle beat eager staging on both at 1×. Direct push had the lowest P50 in five of six settings and used more reserved GPU memory-time. The five-policy held-out matrix remains open. [Pilot matrix](../results/four_policy_matrix/README.md)

**Part 3 complete.** Pulled Lauren’s held-out trace, predicted policy, and network policies. Added the four-group progressive prefill baseline and verified that decode waits for all four copies. In the 512-token sample pilot, it used more staged GPU memory-time and had higher P50/P99 than eager staging at both budgets. Part 4 still needs the 512-token pull–oracle checkpoint and the held-out matrix. [Progressive prefill results](../results/progressive_prefill/README.md)
