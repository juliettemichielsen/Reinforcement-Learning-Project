#!/bin/bash

# Stop if a training run fails.
set -e
# Use the device provided in the terminal command.
DEVICE=${1:-cpu}
# Allow the training budget to be configured.
ITERATIONS=${2:-50}
# Train each architecture using the same random seeds.
for seed in 0 1 2
do
    for critic in standard attention uniform matched_mlp
    do
