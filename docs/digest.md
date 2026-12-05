# Project digest

**2026-12-05. Part 2 is complete.** Two H100 prefill workers feed one A100 decode worker through a shared weighted network, bounded CPU buffer, and FIFO PCIe engine. GPU KV pages, growth headroom, and decode slots are tracked separately. Eager staging uses the shared controller contract. The [100-request Mooncake smoke replay](../results/kv_part2_mooncake/README.md) completed every request and verified the common event log and metrics. Raw output is written under git-ignored `.results/`.

**Part 3.** On `abrianna/part-3`, the SplitwiseSim core moved into `splitwise_sim/` and the staging extensions live in `kvstage/`. The `run.py` entry point and smoke script retain their existing commands. Lauren's DirectPush policy now drives prefill-time reservation and direct network transfers. The deterministic simulator tests verify 60/100/140 ms behavior using a test-only timed policy and Lauren's buffered pull. Production oracle validation, predicted timing, and decode profile calibration remain open. Progressive prefill timing depends on whether it is included in the final comparison.

Use [the proposal](proposal.txt) first and [the feedback](feedback.txt) second. The [derived tasks](task_list.txt) and [progress checklist](progress_checklist.md) track implementation. Record issues in [the archive](archive.md).
