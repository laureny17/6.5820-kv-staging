#!/usr/bin/env bash

# Run from the repository root. Extra Hydra overrides are optional.
python run.py \
    applications.0.scheduler=kv_round_robin \
    cluster=half_half \
    cluster.servers.0.count=1 \
    cluster.servers.1.count=2 \
    start_state=splitwise \
    start_state.split_type=heterogeneous \
    start_state.prompt.num_instances=2 \
    start_state.prompt.max_batch_size=64 \
    start_state.prompt.max_batch_tokens=8192 \
    start_state.token.max_batch_size=64 \
    performance_model=db \
    trace.filename=test_trace \
    output_dir=.results/kv_staging_smoke \
    debug=True \
    seed=0 \
    "$@"
