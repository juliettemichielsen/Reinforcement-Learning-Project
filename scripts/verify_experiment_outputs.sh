#!/bin/bash

# Stop if a required result is missing.
set -e

for seed in 0 1 2
do
    for model in standard attention uniform matched_mlp
    do

        RUN="${model}_open_r4_s${seed}"

        echo "Checking ${RUN}"

        # Verify training checkpoints and configuration.
        test -s "runs/${RUN}/policy.pt"
        test -s "runs/${RUN}/critic.pt"
        test -s "runs/${RUN}/config.json"
        test -s "runs/${RUN}/log.csv"

        # Verify scenario-level and episode-level results.
        test -s "results/database/${RUN}/summary.csv"
        test -s "results/database/${RUN}/episodes.csv"

    done
done

# Verify the combined analysis files.
test -s results/attention_analysis/combined_results.csv
test -s results/attention_analysis/model_summary.csv
test -s results/attention_analysis/paired_comparisons.csv
test -s results/attention_analysis/metadata.json

# Verify the primary experimental figures.
test -s results/attention_figures/01_success_rate.png
test -s results/attention_figures/02_fault_cost.png
test -s results/attention_figures/03_fault_types.png

echo "All core benchmark outputs are present."
