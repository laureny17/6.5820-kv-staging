#!/usr/bin/env bash
# First experiment matrix: every policy x 3 load levels x 2 GPU KV budgets on
# the held-out replay trace (72 runs, about 2 hours). Run from the repo root.
#
# Safe to rerun: finished runs are skipped, so an interrupted matrix resumes.
# caffeinate keeps the Mac awake while it runs (it still sleeps if the lid closes).
# Results: .results/first_matrix/summary.csv
# Figures (made at the end): .results/first_matrix/figures/
set -euo pipefail

[[ -f .venv/bin/activate ]] && source .venv/bin/activate

POLICIES=(
  # baselines
  DirectPush BufferedPull EagerStaged ProgressivePrefill
  # decode-timed copying: oracle, and predicted at safety margins 0 / 0.5 / 1 copy time
  DecodeTimedOracle DecodeTimedPredicted@0 DecodeTimedPredicted@0.5 DecodeTimedPredicted@1
  # network rules (all with buffered pull's copy rule)
  BufferedPull+fifo BufferedPullSmallestFirst AdmissionPullOracle AdmissionPullPredicted
)
RATES=(0.05 0.125 0.15)   # light, near saturation, overloaded (results/arrival_rate_replay)
BUDGETS=(160 40)          # GPU KV budget in GiB

caffeinate -i python -m tools.run_matrix \
  --policies "${POLICIES[@]}" --rates "${RATES[@]}" --budgets "${BUDGETS[@]}" \
  --out .results/first_matrix "$@"

# Skip figures on a dry run (nothing was simulated).
if [[ " $* " != *" --dry-run "* ]]; then
  python -m tools.analyze_results .results/first_matrix/summary.csv
fi
