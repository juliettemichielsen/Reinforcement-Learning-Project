#!/bin/bash

# Stop if an evaluation command fails.
set -e
# Evaluate each trained model on the development scenarios.
for seed in 0 1 2
do
    for critic in standard attention uniform matched_mlp
    do
 RUN_NAME="${critic}_open_r4_s${seed}"
