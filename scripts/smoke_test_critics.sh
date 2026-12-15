#!/bin/bash

# Stop immediately if any training command fails.
set -e
# Test every critic using a short training session.
for critic in standard attention uniform matched_mlp
do
echo "Testing critic: $critic"

    python -m experiments.database.train \
        --env open \
        --robots 4 \
        --critic_type "$critic" \
        --run_name "smoke_${critic}" \
        --init_actor none \
        --n_iters 2 \
        --frames_per_round 1200 \
        --device cpu \
        --seed 0
done
echo "All critic smoke tests completed."
