#!/usr/bin/env bash

# Run from the repository root. Extra Hydra overrides are optional.
# The huge max_preemptions turns off SplitwiseSim's rule that lets a waiting
# request bump a running one, so a staged request waits until a slot frees.
python run.py \
    applications.0.scheduler=kv_staging \
    cluster=half_half \
    cluster.servers.0.count=1 \
    cluster.servers.1.count=2 \
    start_state=splitwise \
    start_state.split_type=heterogeneous \
    start_state.prompt.num_instances=2 \
    start_state.prompt.max_batch_size=64 \
    start_state.prompt.max_batch_tokens=8192 \
    start_state.token.max_batch_size=64 \
    start_state.token.max_preemptions=1000000000 \
    performance_model=db \
    trace.filename=test_trace \
    output_dir=.results/kv_staging_smoke \
    debug=True \
    seed=0 \
    "$@"
