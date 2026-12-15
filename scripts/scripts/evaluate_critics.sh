#!/bin/bash

# Stop if an evaluation command fails.
set -e
# Evaluate each trained model on the development scenarios.
for seed in 0 1 2
do
    for critic in standard attention uniform matched_mlp
    do
 RUN_NAME="${critic}_open_r4_s${seed}"
echo "Evaluating: $RUN_NAME"

        # Use the existing scenario database evaluation pipeline.
        python -m experiments.database.run \
            --who "$RUN_NAME" \
            --split dev \
            --env open \
            --robots 4 \
            --sample 30 \
            --episodes 20
  done
done
