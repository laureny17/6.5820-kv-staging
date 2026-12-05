# Project digest

**2026-12-05.** All three requests completed in the stock Splitwise-HA smoke test on CPython 3.11.18. A follow-up one-request run verified prefill completion, KV transfer completion, decode admission, and the first decode token. The node CSV now includes time to first decode token, which measured 0.773679 s for request 0. Selected outputs from both runs are in [results/](../results/). Raw simulator outputs are under git-ignored `.results/`. The next unchecked items include converting the first 100 Mooncake conversation requests, agreeing on the controller interface, and building the policy test harness. Project-specific staging and experiments remain open.

Use [the proposal](proposal.txt) first and [the feedback](feedback.txt) second. The [derived tasks](task_list.txt) and [progress checklist](progress_checklist.md) track implementation. Record issues in [the archive](archive.md).
