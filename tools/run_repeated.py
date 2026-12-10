"""
Run the same policy matrix on several workloads (for example the synthetic
seeds plus the replay trace) and combine the results into one CSV with a
`workload` column, so results can be reported with confidence intervals.

Usage (from the repo root; everything after -- goes to tools.run_matrix):
    python -m tools.run_repeated --jobs 3 --out .results/repeated \
        --traces traces/synthetic/seed_*.csv traces/mooncake_conv_replay.csv \
        -- --policies BufferedPull DecodeTimedOracle --rates 0.125 --budgets 160

Each workload's runs go in <out>/<workload>/ (workload = trace file name
without .csv), with that matrix's log in <out>/<workload>/run_matrix.log.
Combined results: <out>/summary.csv. Like run_matrix, finished runs are
skipped when the command is repeated.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def workload_name(trace) -> str:
    return Path(trace).stem


def matrix_command(trace, out_dir, matrix_args) -> list[str]:
    """The run_matrix command for one workload, writing into out_dir/<workload>/."""
    return [sys.executable, "-m", "tools.run_matrix", "--trace", str(trace),
            "--out", str(Path(out_dir) / workload_name(trace)), *matrix_args]


def combine(out_dir, workloads) -> pd.DataFrame:
    """Stack each workload's summary.csv, tagged with its workload name; skip missing ones."""
    frames = []
    for name in workloads:
        path = Path(out_dir) / name / "summary.csv"
        if path.exists():
            frames.append(pd.read_csv(path).assign(workload=name))
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return combined[["workload", *[c for c in combined.columns if c != "workload"]]]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ours, matrix_args = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", nargs="+", required=True, help="one trace CSV per workload")
    p.add_argument("--out", default=".results/repeated")
    p.add_argument("--jobs", type=int, default=1, help="workloads to run at the same time")
    args = p.parse_args(ours)

    names = [workload_name(t) for t in args.traces]
    if len(set(names)) != len(names):
        raise SystemExit("trace file names must be distinct; they name the output folders")
    out = Path(args.out).resolve()

    def run(trace):
        command = matrix_command(trace, out, matrix_args)
        log_dir = out / workload_name(trace)
        log_dir.mkdir(parents=True, exist_ok=True)
        print(f"starting  {workload_name(trace)}", file=sys.stderr)
        with open(log_dir / "run_matrix.log", "a") as log:
            code = subprocess.run(command, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{'finished' if code == 0 else 'FAILED  '}  {workload_name(trace)}", file=sys.stderr)
        return code

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        codes = list(pool.map(run, args.traces))

    combined = combine(out, names)
    if not combined.empty:
        combined.to_csv(out / "summary.csv", index=False)
        print(f"wrote {out / 'summary.csv'} ({len(combined)} runs, {len(names)} workloads)",
              file=sys.stderr)
    if any(codes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
