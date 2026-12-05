"""
Run the simulator once for every combination of policy, arrival-rate
multiplier, and GPU KV budget, and collect every run's metrics into one
summary CSV.

Example (from the repo root):
    python -m tools.run_matrix --policies BufferedPull DecodeTimedOracle \
        DecodeTimedPredicted@0 DecodeTimedPredicted@0.5 \
        --rates 0.25 0.6 1 --budgets 40 160 --out .results/first_matrix

Each run goes in <out>/runs/<budget>gib_<rate>x_<policy>/. Finished runs are
skipped when the command is repeated, so an interrupted matrix can resume.
Results: <out>/summary.csv.
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from kvstage.metrics import summarize


def scale_arrivals(trace: pd.DataFrame, multiplier: float) -> pd.DataFrame:
    """
    Return a copy of the trace with requests arriving `multiplier` times as
    fast: every arrival time is divided by it. Request order, sizes, and
    simultaneous arrivals are unchanged. Matches the arrival-rate pilot.
    """
    if multiplier <= 0:
        raise ValueError("arrival multiplier must be positive")
    scaled = trace.copy()
    scaled["arrival_timestamp"] = scaled["arrival_timestamp"] / multiplier
    return scaled


def write_scaled_trace(trace_path, multiplier, out_dir) -> Path:
    """Write the scaled trace once per multiplier and return its path."""
    out = Path(out_dir) / f"trace_{multiplier:g}.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        scale_arrivals(pd.read_csv(trace_path), multiplier).to_csv(out, index=False)
    return out


# --- running the grid -------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_SCRIPT = REPO_ROOT / "scripts" / "run_kv_staging_smoke.sh"


def parse_policy(spec: str):
    """
    "BufferedPull" -> ("BufferedPull", {}).
    "DecodeTimedPredicted@0.5" -> the predicted policy with a 0.5-copy-time margin.
    """
    name, _, margin = spec.partition("@")
    env = {"KV_STAGING_PREDICTOR_MARGIN": margin} if margin else {}
    return name, env


def build_run(trace_path, budget, multiplier, spec, slots, out_dir, overrides=()):
    """Return (command, extra environment, run directory) for one simulator run."""
    name, policy_env = parse_policy(spec)
    run_dir = Path(out_dir) / "runs" / f"{budget:g}gib_{multiplier:g}x_{spec}"
    env = {"KV_STAGING_GPU_KV_BUDGET_GIB": f"{budget:g}",
           "KV_STAGING_COPY_POLICY": f"kvstage.policies.{name}", **policy_env}
    command = ["bash", str(RUN_SCRIPT), f"trace.path={trace_path}",
               f"start_state.token.max_batch_size={slots}", f"output_dir={run_dir}",
               *overrides]
    return command, env, run_dir


def summary_row(budget, multiplier, spec, metrics):
    """One summary CSV row, with column names matching the earlier pilot CSVs."""
    row = {"gpu_budget_gib": budget, "arrival_multiplier": multiplier, "policy": spec}
    waits = metrics.pop("copy_wait_request_seconds", {})
    row.update(metrics)
    row.update({f"{reason}_request_seconds": seconds for reason, seconds in waits.items()})
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", default=str(REPO_ROOT / "traces" / "mooncake_conv_replay.csv"))
    p.add_argument("--policies", nargs="+", required=True,
                   help="policy class names in kvstage.policies; NAME@M sets a predictor margin")
    p.add_argument("--rates", nargs="+", type=float, required=True, help="arrival multipliers")
    p.add_argument("--budgets", nargs="+", type=float, required=True, help="GPU KV budgets in GiB")
    p.add_argument("--slots", type=int, default=4, help="decode batch slots")
    p.add_argument("--out", default=".results/matrix")
    p.add_argument("--override", action="append", default=[], help="extra Hydra override")
    p.add_argument("--rerun", action="store_true", help="rerun even if a run already finished")
    p.add_argument("--dry-run", action="store_true", help="print commands without running")
    args = p.parse_args(argv)

    out = Path(args.out).resolve()
    rows = []
    # Make `python` in the run script resolve to this interpreter (e.g. the venv).
    base_env = {**os.environ,
                "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    for budget in args.budgets:
        for rate in args.rates:
            trace = write_scaled_trace(args.trace, rate, out / "traces")
            for spec in args.policies:
                command, env, run_dir = build_run(trace, budget, rate, spec, args.slots,
                                                  out, args.override)
                events = run_dir / "staging_events_0.csv"
                label = f"{budget:g} GiB, {rate:g}x, {spec}"
                if args.dry_run:
                    print(" ".join(f"{k}={v}" for k, v in env.items()), " ".join(command))
                    continue
                if args.rerun or not events.exists():
                    print(f"running   {label}", file=sys.stderr)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    with open(run_dir / "runner.log", "w") as log:
                        result = subprocess.run(command, env={**base_env, **env}, cwd=REPO_ROOT,
                                                stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode != 0:
                        print(f"FAILED    {label} (see {run_dir / 'runner.log'})", file=sys.stderr)
                        continue
                else:
                    print(f"skipping  {label} (already done)", file=sys.stderr)
                with open(events, newline="") as f:
                    rows.append(summary_row(budget, rate, spec, summarize(csv.DictReader(f))))
                # Rewrite after every run so a crash midway keeps finished results.
                pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    if rows:
        print(f"wrote {out / 'summary.csv'} ({len(rows)} runs)", file=sys.stderr)


if __name__ == "__main__":
    main()
