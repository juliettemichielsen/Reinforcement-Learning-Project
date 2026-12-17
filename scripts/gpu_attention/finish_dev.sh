#!/bin/bash
set -euo pipefail

cd ~/Reinforcement-Learning-Project
source .venv/bin/activate

for MODEL in standard attention uniform matched_mlp; do
    for ITER in 16 32 48 64 80 88; do
        TARGET=$(printf "%06d" "$ITER")

        for SEED in 0 1 2; do
            NAME="convergence_gpu_${MODEL}_s${SEED}"
            OUT="results/convergence_gpu/${NAME}/iter_${TARGET}"

            if [ -s "$OUT/summary.csv" ]; then
                echo "SKIP: $NAME $ITER"
                continue
            fi

            echo "EVALUATING: $NAME $ITER"

            python -u -m experiments.database.run_convergence \
                --who "$NAME/checkpoints/iter_$TARGET" \
                --split dev \
                --env open \
                --robots 4 \
                --episodes 20 \
                --no_twins \
                --device cuda \
                --out "$OUT"
        done
    done
done

echo "ALL DEV EVALUATIONS COMPLETED"
