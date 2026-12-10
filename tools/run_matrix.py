"""
Run the simulator once for every combination of policy, arrival-rate
multiplier, and GPU KV budget, and collect every run's metrics into one
summary CSV.

Example (from the repo root):
    python -m tools.run_matrix --policies BufferedPull DecodeTimedOracle \
        DecodeTimedPredicted@0 DecodeTimedPredicted@0.5 \
        --rates 0.25 0.6 1 --budgets 40 160 --out .results/first_matrix

Each run goes in <out>/runs/<budget>gib_<rate>x_<policy>/ (prefixed with
<size>cpu_ when --cpu-buffers is given, and <speed>net_ when
--network-bandwidths is given). Finished runs are
skipped when the command is repeated, so an interrupted matrix can resume.
Results: <out>/summary.csv.

A rate whose scaled trace has arrivals after the simulator's end_time is
skipped: the simulator would stop before every request arrived, and the
missing requests would not show up as unfinished. Raise the limit with
--override end_time=<seconds> if needed.
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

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


# What NAME@VALUE sets, for policies where it isn't the predictor margin.
AT_SETTINGS = {"BufferedPullSmallestFirstAged": "KV_STAGING_AGE_LIMIT_S"}


def parse_policy(spec: str):
    """
    "BufferedPull" -> ("BufferedPull", {}).
    "DecodeTimedPredicted@0.5" -> the predicted policy with a 0.5-copy-time margin.
    "BufferedPullSmallestFirstAged@20" -> smallest-first with a 20 s age limit.
    "BufferedPull+fifo" -> buffered pull with the network serving one transfer
        at a time, oldest first, instead of sharing bandwidth.
    Both can be combined: "DecodeTimedPredicted@0.5+fifo".
    """
    base, _, flag = spec.partition("+")
    if flag not in ("", "fifo"):
        raise ValueError(f"unknown policy option +{flag} in {spec!r}; only +fifo is supported")
    name, _, value = base.partition("@")
    env = {}
    if value:
        env[AT_SETTINGS.get(name, "KV_STAGING_PREDICTOR_MARGIN")] = value
    if flag == "fifo":
        env["KV_STAGING_SHARE_NETWORK_BANDWIDTH"] = "false"
    return name, env


def build_run(trace_path, budget, multiplier, spec, slots, out_dir, overrides=(), cpu_buffer=None,
              network_bandwidth=None):
    """
    Return (command, extra environment, run directory) for one simulator run.
    cpu_buffer (GiB) is only set when given; otherwise the config default (64)
    applies and the run directory name is unchanged. network_bandwidth (GiB/s)
    works the same way, with a default of 25.
    """
    name, policy_env = parse_policy(spec)
    prefix = "" if cpu_buffer is None else f"{cpu_buffer:g}cpu_"
    if network_bandwidth is not None:
        prefix += f"{network_bandwidth:g}net_"
    run_dir = Path(out_dir) / "runs" / f"{prefix}{budget:g}gib_{multiplier:g}x_{spec}"
    env = {"KV_STAGING_GPU_KV_BUDGET_GIB": f"{budget:g}",
           "KV_STAGING_COPY_POLICY": f"kvstage.policies.{name}", **policy_env}
    if cpu_buffer is not None:
        env["KV_STAGING_CPU_BUFFER_GIB"] = f"{cpu_buffer:g}"
    if network_bandwidth is not None:
        env["KV_STAGING_NETWORK_BANDWIDTH_GIBPS"] = f"{network_bandwidth:g}"
    command = ["bash", str(RUN_SCRIPT), f"trace.path={trace_path}",
               f"start_state.token.max_batch_size={slots}", f"output_dir={run_dir}",
               *overrides]
    return command, env, run_dir


def simulator_end_time(overrides=()) -> float:
    """The simulator's end_time: from an end_time=... override, else configs/config.yaml."""
    for override in overrides:
        key, _, value = override.partition("=")
        if key.lstrip("+") == "end_time":
            return float(value)
    return float(OmegaConf.load(REPO_ROOT / "configs" / "config.yaml").end_time)


def summary_row(budget, multiplier, spec, metrics, requests_in_trace=None, cpu_buffer=None,
                network_bandwidth=None):
    """One summary CSV row, with column names matching the earlier pilot CSVs."""
    row = {"gpu_budget_gib": budget, "arrival_multiplier": multiplier}
    if cpu_buffer is not None:
        row["cpu_buffer_gib"] = cpu_buffer
    if network_bandwidth is not None:
        row["network_gibps"] = network_bandwidth
    row.update({"policy": spec, "requests_in_trace": requests_in_trace})
    # None when the breakdown isn't defined (e.g. progressive prefill, where a
    # request's four KV groups wait for different things at once).
    waits = metrics.pop("copy_wait_request_seconds", None) or {}
    row.update(metrics)
    row.update({f"{reason}_request_seconds": seconds for reason, seconds in waits.items()})
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", default=str(REPO_ROOT / "traces" / "mooncake_conv_replay.csv"))
    p.add_argument("--policies", nargs="+", required=True,
                   help="policy class names in kvstage.policies; NAME@M sets a predictor "
                        "margin, NAME+fifo serves the network one transfer at a time")
    p.add_argument("--rates", nargs="+", type=float, required=True, help="arrival multipliers")
    p.add_argument("--budgets", nargs="+", type=float, required=True, help="GPU KV budgets in GiB")
    p.add_argument("--cpu-buffers", nargs="+", type=float, default=[None],
                   help="CPU buffer sizes in GiB (default: the config's 64 GiB, with no "
                        "cpu_buffer_gib column). Each transfer reserves its whole cache, so "
                        "a buffer smaller than the largest cache stalls that request")
    p.add_argument("--network-bandwidths", nargs="+", type=float, default=[None],
                   help="prefill-to-decode link speeds in GiB/s (default: the config's 25, "
                        "with no network_gibps column)")
    p.add_argument("--slots", type=int, default=4, help="decode batch slots")
    p.add_argument("--out", default=".results/matrix")
    p.add_argument("--override", action="append", default=[], help="extra Hydra override")
    p.add_argument("--rerun", action="store_true", help="rerun even if a run already finished")
    p.add_argument("--dry-run", action="store_true", help="print commands without running")
    args = p.parse_args(argv)

    out = Path(args.out).resolve()
    end_time = simulator_end_time(args.override)
    rows = []
    incomplete = []
    # Make `python` in the run script resolve to this interpreter (e.g. the venv).
    base_env = {**os.environ,
                "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    for budget in args.budgets:
        for rate in args.rates:
            trace = write_scaled_trace(args.trace, rate, out / "traces")
            arrivals = pd.read_csv(trace)["arrival_timestamp"]
            if arrivals.max() > end_time:
                print(f"SKIPPING  {budget:g} GiB, {rate:g}x: last arrival at {arrivals.max():.0f} s "
                      f"is after the simulator's end_time ({end_time:.0f} s), so some requests "
                      f"would never arrive. Use --override end_time=<seconds> to raise it.",
                      file=sys.stderr)
                continue
            grid = ((c, n, p) for c in args.cpu_buffers for n in args.network_bandwidths
                    for p in args.policies)
            for cpu_buffer, network, spec in grid:
                command, env, run_dir = build_run(trace, budget, rate, spec, args.slots,
                                                  out, args.override, cpu_buffer, network)
                events = run_dir / "staging_events_0.csv"
                label = f"{budget:g} GiB, {rate:g}x, {spec}"
                if cpu_buffer is not None:
                    label += f", {cpu_buffer:g} GiB CPU buffer"
                if network is not None:
                    label += f", {network:g} GiB/s network"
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
                    rows.append(summary_row(budget, rate, spec, summarize(csv.DictReader(f)),
                                            requests_in_trace=len(arrivals), cpu_buffer=cpu_buffer,
                                            network_bandwidth=network))
                row = rows[-1]
                if row.get("requests_completed", 0) < len(arrivals):
                    incomplete.append(f"{label}: {row.get('requests_completed')} of "
                                      f"{len(arrivals)} requests completed")
                # Rewrite after every run so a crash midway keeps finished results.
                pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    if rows:
        print(f"wrote {out / 'summary.csv'} ({len(rows)} runs)", file=sys.stderr)
    if incomplete:
        # A run that stops early (e.g. a deadlock) leaves requests that never
        # finish; its metrics only cover the requests that did.
        print(f"WARNING   {len(incomplete)} run(s) did not complete every request:", file=sys.stderr)
        for line in incomplete:
            print(f"            {line}", file=sys.stderr)


if __name__ == "__main__":
    main()
