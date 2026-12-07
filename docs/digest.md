# Project digest

**2026-12-05. Part 2 is complete.** Two H100 prefill workers feed one A100 decode worker through a shared weighted network, bounded CPU buffer, and FIFO PCIe engine. GPU KV pages, growth headroom, and decode slots are tracked separately. Eager staging uses the shared controller contract. The [100-request Mooncake smoke replay](../results/kv_part2_mooncake/README.md) completed every request and verified the common event log and metrics. Raw output is written under git-ignored `.results/`.

**Part 3.** The SplitwiseSim core lives in `splitwise_sim/` and the project extensions live in `kvstage/`. The `run.py` entry point and smoke script keep their existing commands. Lauren's DirectPush policy drives prefill-time reservation and direct network transfers. Her production oracle passed the 60–100 ms and 100–140 ms simulator cases, and buffered pull passed the tight-pages case. Each policy also completed all 100 requests in a four-slot Mooncake smoke run. Predicted timing and decode profile calibration remain open. Progressive prefill timing depends on whether it is included in the final comparison.

Use [the proposal](proposal.txt) first and [the feedback](feedback.txt) second. The [derived tasks](task_list.txt) and [progress checklist](progress_checklist.md) track implementation. Record issues in [the archive](archive.md).

**Part 4 checkpoint.** The [40 and 160 GiB pilot](../results/pull_oracle_checkpoint/README.md) is complete. The oracle had little effect at 40 GiB. At 160 GiB, it reduced median time to first decode token by 12.7% with about the same staged GPU GB·s. All four runs completed. Decode calibration and the held-out replay remain open before the full experiment matrix.

**Arrival-rate pilot.** All eight buffered-pull runs completed. At 160 GiB and four decode slots, 0.25×, 0.60×, and 1× were light, near saturation, and overloaded on the sample. Recheck these candidates on the held-out workload before running the full matrix. [Pilot results](../results/arrival_rate_pilot/README.md)

**Rate pilot across budgets.** All three rates drained at 40 GiB. The 0.60× run left 55 requests in the system at last arrival, compared with 16 at 160 GiB. Keep identical provisional rates to expose the difference in memory pressure. [Budget comparison](../results/arrival_rate_pilot/budget_check.csv)

**Bandwidth pilot.** The independent network and PCIe sweeps are complete on the 100-request sample. All runs completed. The oracle's largest P50 and P99 reductions were 8.09 s and 21.56 s at 16 GiB/s PCIe, with about the same staged GPU GB·s. [Bandwidth results](../results/bandwidth_pilot/README.md)

**CPU buffer pilot.** All six runs at 32, 64, and 128 GiB drained without exceeding CPU capacity. The 128 GiB buffer reduced time waiting for CPU space and roughly doubled reserved CPU GiB·s versus 64 GiB. Buffered pull recorded its lowest sample P50/P99 at 64 GiB and the oracle at 128 GiB. [CPU buffer results](../results/cpu_buffer_pilot/README.md)

**Prompt-length pilot.** The oracle improved first-decode latency at all three fixed prompt lengths. At 8,192 tokens it lowered P50 by 7.73 s, P99 by 21.10 s, and staged GPU memory-time by 47.72 GB·s. Both policies encountered prefill memory pressure in that case. [Prompt-length results](../results/prompt_length_pilot/README.md)

**Output-length variance pilot.** All six runs completed with the same 11,165 output tokens. Oracle P50 gains were 4.12 s for nearly uniform lengths, 4.10 s for original capped lengths, and 4.32 s for the more variable mix. [Variance results](../results/output_variance_pilot/README.md)

**Decode timing sensitivity.** The optional 512-token batch profile preserved a 3.77 s oracle P50 gain at 160 GiB, compared with 4.10 s under stock timing. The stock model remains the default. Actual-context hardware validation is still open. [Timing results](../results/decode_timing_pilot/README.md)

**Four-policy matrix pilot.** All 24 configurations completed on the sample. At 160 GiB, the oracle had a lower P50 and higher P99 than eager staging at 0.60×, and eager staging beat the oracle on both at 1×. Eager staging used 7–16 times the staged GPU memory-time in those settings. Direct push had the lowest P50 in five of six settings and used more reserved GPU memory-time. The five-policy held-out matrix remains open. [Pilot matrix](../results/four_policy_matrix/README.md)

**Part 3 complete.** Pulled Lauren’s held-out trace, predicted policy, and network policies. Added the four-group progressive prefill baseline and verified that decode waits for all four copies. In the 512-token sample pilot, it used more staged GPU memory-time than eager staging at both budgets. Its P50/P99 were higher at 40 GiB and slightly lower at 160 GiB. Part 4 still needs the 512-token pull–oracle checkpoint and the held-out matrix. [Progressive prefill results](../results/progressive_prefill/README.md)
