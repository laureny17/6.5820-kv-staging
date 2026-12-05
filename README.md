# Scheduling KV-Cache Transfers in Disaggregated LLM Serving

In disaggregated LLM serving, prefill and decode run on separate GPUs, so each request's KV cache (often gigabytes) has to cross the network from a prefill GPU to the decode machine before decoding can start. This project compares policies for moving that KV cache through the path below: when to send it over the shared network, and when to copy it from the decode machine's CPU memory into scarce decode GPU memory.

```
prefill GPUs ──shared network──▶ CPU buffer (decode machine) ──PCIe──▶ decode GPU
```

We test whether predicting when a decode slot will free up helps, both for timing the CPU→GPU copy and for ordering transfers on the network, and characterize which policy works best under which load and memory conditions. It is a simulation study built on [SplitwiseSim](https://github.com/Mutinifni/splitwise-sim).

*6.5820 (Computer Networks) final project · Abrianna Zhang, Lauren Yoo*

## Policies

| Group | Policy | Rule |
|---|---|---|
| Baselines | `DirectPush` | Reserve decode GPU memory at prefill start; skip the CPU buffer |
| | `BufferedPull` | Stage KV in CPU; copy once a decode slot and GPU pages are free |
| | `EagerStaged` | Stage KV in CPU; copy as soon as GPU pages are free |
| | `ProgressivePrefill` | Release KV in four layer groups during prefill |
| Decode-timed copy | `DecodeTimedOracle` | Time the copy to land when a slot frees, using true output lengths (upper bound) |
| | `DecodeTimedPredicted` | Same, using estimated remaining lengths, with a safety margin |
| Network rules | `BufferedPull` + FIFO | Send transfers one at a time, oldest first |
| | `BufferedPullSmallestFirst` | Give the link to the transfer with the fewest bytes left |
| | `AdmissionPullOracle` / `Predicted` | Hold each transfer until its decode slot is close |

All policies are in [`kvstage/policies.py`](kvstage/policies.py); the simulator–policy interface is [`kvstage/interface.py`](kvstage/interface.py).

## Repository layout

| Path | Contents |
|---|---|
| [`kvstage/`](kvstage/) | Policies, predictor, staging scheduler, shared network and PCIe links, GPU page accounting, event log, metrics |
| [`splitwise_sim/`](splitwise_sim/) | Simulator core from SplitwiseSim: event loop, batching, hardware and performance models |
| [`tools/`](tools/) | Mooncake trace conversion, experiment runner, load statistics, figures |
| [`traces/`](traces/) | Request traces (see [Data](#data)) |
| [`scripts/`](scripts/) | Run scripts, including the main experiment |
| [`results/`](results/) | Selected results from pilots and checks, each with a README |
| [`docs/`](docs/) | Proposal, feedback, progress checklist, [original SplitwiseSim docs](docs/splitwisesim.md) |

## Setup

Python 3.11:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

## Running

Main experiment (every policy × 3 load levels × 2 GPU KV budgets, about 2 hours, resumable), then figures:

```bash
bash scripts/run_first_matrix.sh
# results: .results/first_matrix/summary.csv
# figures: .results/first_matrix/figures/
```

A single run on the 100-request sample:

```bash
KV_STAGING_COPY_POLICY=kvstage.policies.BufferedPull \
  bash scripts/run_kv_staging_smoke.sh trace.filename=mooncake_conv_100
```

Custom sweeps: `python -m tools.run_matrix --help`. Settings such as bandwidths, buffer size, and output cap are `KV_STAGING_*` environment variables in [`configs/orchestrator_repo/schedulers/kv_staging.yaml`](configs/orchestrator_repo/schedulers/kv_staging.yaml).

## Data

Requests come from the public [Mooncake](https://github.com/kvcache-ai/Mooncake) conversation trace, filtered to prompts of at most 8,192 tokens (the performance model's profiled range). `python -m tools.make_heldout_traces` splits it in arrival order: the first 2,000 requests build the remaining-length predictor (`traces/mooncake_conv_history.csv`), and the remaining 4,590 are the simulation workload (`traces/mooncake_conv_replay.csv`). Load levels were chosen in [`results/arrival_rate_replay/`](results/arrival_rate_replay/README.md).

## Acknowledgments

This repository is a fork of [SplitwiseSim](https://github.com/Mutinifni/splitwise-sim) (MIT License), a discrete-event simulator of LLM inference clusters built to evaluate Splitwise's prefill/decode disaggregation.

**From SplitwiseSim** (in [`splitwise_sim/`](splitwise_sim/)): the event loop; requests as graphs of prefill tasks, decode tasks, and KV transfers; continuous batching on each instance; the profiled performance model for DGX-A100/H100 iteration times; and the Hydra configuration system. Its original documentation is in [`docs/splitwisesim.md`](docs/splitwisesim.md).

**Added for this project** (mostly in [`kvstage/`](kvstage/)):

- a shared network link with weighted bandwidth sharing, replacing SplitwiseSim's per-transfer link (which never contends for bandwidth)
- a bounded CPU staging buffer and a PCIe copy engine on the decode machine
- paged GPU KV allocation that grows during decode, with decode slots tracked separately
- the policy interface, KV transfer policies, and remaining-length predictor
- an event log and metrics measured to the first decode token (SplitwiseSim's time to first token ends at prefill, before any transfer)
- Mooncake trace conversion, the experiment runner, and figure scripts

SplitwiseSim accompanies:

> Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini. "Splitwise: Efficient Generative LLM Inference Using Phase Splitting", ISCA 2024.
