#!/usr/bin/env bash

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PACKAGE=experiments.dataset_curriculum_v3
ROOT=results/dataset_curriculum_v3

echo "POSTPROCESSING STARTED: $(date)"

python -m "$PACKAGE.audit"
python -m "$PACKAGE.report"
python -m "$PACKAGE.statistics"
python -m "$PACKAGE.plot_final"
python -m "$PACKAGE.fault_breakdown"

if python -m "$PACKAGE.convergence"; then
    echo "CONVERGENCE ANALYSIS COMPLETE"
else
    echo "WARNING: CONVERGENCE ANALYSIS FAILED OR INCOMPLETE"
fi

python -m "$PACKAGE.compare_versions"
python -m "$PACKAGE.final_report"

date > "$ROOT/postprocess_complete.txt"

echo "POSTPROCESSING COMPLETE: $(date)"
