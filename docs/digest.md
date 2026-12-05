# Project digest

**2026-12-05. Part 2 is complete.** Two H100 prefill workers feed one A100 decode worker through a shared weighted network, bounded CPU buffer, and FIFO PCIe engine. GPU KV pages, growth headroom, and decode slots are tracked separately. Eager staging uses the shared controller contract. The [100-request Mooncake smoke replay](../results/kv_part2_mooncake/README.md) completed every request and verified the common event log and metrics. Raw output is written under git-ignored `.results/`.

Lauren's three baseline policies and their unit tests are merged. Eager staged and buffered pull use the staged simulator path. Part 3 still needs direct push's GPU-to-GPU transfer path, the oracle, and predicted decode timing. Decode profile calibration and the full-replay filtering decision are open. The first comparison remains buffered pull versus the oracle under both GPU KV budgets.

Use [the proposal](proposal.txt) first and [the feedback](feedback.txt) second. The [derived tasks](task_list.txt) and [progress checklist](progress_checklist.md) track implementation. Record issues in [the archive](archive.md).
