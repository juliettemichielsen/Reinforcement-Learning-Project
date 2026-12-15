#!/bin/bash

# Stop immediately if a command fails.
set -e

# Require the name of an existing GRU training run.
RUN_NAME=${1:?Provide the GRU run name}

DEVICE=${2:-cpu}

# Verify that the required checkpoint files exist.
test -f "runs/${RUN_NAME}/policy.pt"
test -f "runs/${RUN_NAME}/config.json"

# Evaluate the recurrent policy using the shared database.
python -m experiments.database.run \
    --who "$RUN_NAME" \
    --split dev \
    --env open \
    --robots 4 \
    --sample 30 \
    --episodes 20 \
    --device "$DEVICE" \
    --out "results/gru_benchmark/${RUN_NAME}"

# Verify that the evaluation generated a result file.
test -s "results/gru_benchmark/${RUN_NAME}/summary.csv"

echo "GRU evaluation completed."
