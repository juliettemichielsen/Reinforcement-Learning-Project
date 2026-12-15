#!/bin/bash

# Stop immediately if any test fails.
set -e

echo "Running architecture tests..."

python -m pytest \
    tests/test_attention.py \
    tests/test_uniform_attention.py \
    tests/test_matched_mlp.py \
    tests/test_critic_factory.py \
    -v

echo "Running analysis tests..."

python -m pytest \
    tests/test_fault_analysis.py \
    tests/test_statistical_analysis.py \
    tests/test_attention_analysis.py \
    tests/test_compare_critics.py \
    tests/test_generalization.py \
    tests/test_trajectory_analysis.py \
    tests/test_gru_comparison.py \
    tests/test_plot_results.py \
    -v

echo "Checking Python syntax..."

python -m compileall \
    transport/attention_critic.py \
    transport/uniform_attention_critic.py \
    transport/matched_mlp_critic.py \
    transport/critic_factory.py \
    analysis

echo "All requested checks completed."
