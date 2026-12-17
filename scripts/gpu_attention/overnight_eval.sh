#!/bin/bash
set -euo pipefail

cd ~/Reinforcement-Learning-Project
source .venv/bin/activate

TARGET=000032
ROOT=results/overnight_gpu
mkdir -p "$ROOT"

MODELS=(standard attention uniform matched_mlp)
SEEDS=(0 1 2)

echo "Waiting for all 12 checkpoints..."

for MODEL in "${MODELS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        NAME="convergence_gpu_${MODEL}_s${SEED}"
        CHECKPOINT="runs/$NAME/checkpoints/iter_$TARGET"

        until [ -s "$CHECKPOINT/policy.pt" ]; do
            echo "$(date): Waiting for $NAME"
            sleep 60
        done

        echo "Checkpoint available: $NAME"
    done
done

echo "All checkpoints available."

for MODEL in "${MODELS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        NAME="convergence_gpu_${MODEL}_s${SEED}"

        for ROBOTS in 4 8; do
            OUT="$ROOT/${NAME}/test_r${ROBOTS}"

            echo "$(date): Evaluating $NAME with $ROBOTS robots"

            python -u -m experiments.database.run_convergence \
                --who "$NAME/checkpoints/iter_$TARGET" \
                --split test \
                --env open \
                --robots "$ROBOTS" \
                --episodes 20 \
                --no_twins \
                --device cuda \
                --out "$OUT"
        done
    done
done

python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("results/overnight_gpu")
rows = []

for model in ["standard", "attention", "uniform", "matched_mlp"]:
    for seed in range(3):
        for robots in [4, 8]:
            path = root / f"convergence_gpu_{model}_s{seed}" / f"test_r{robots}" / "summary.csv"
            df = pd.read_csv(path)

            assert len(df) == 48, path
            assert df["id"].nunique() == 48, path
            assert df["episodes"].eq(20).all(), path
            assert df["delivered"].notna().all(), path

            rows.append({
                "model": model,
                "seed": seed,
                "robots": robots,
                "frames": 2534400,
                "success_pct": 100 * df["delivered"].mean()
            })

results = pd.DataFrame(rows)
results.to_csv(root / "seed_results.csv", index=False)

summary = results.groupby(
    ["robots", "model"]
)["success_pct"].agg(["mean", "std"]).reset_index()

summary.to_csv(root / "final_summary.csv", index=False)
print(summary.to_string(index=False))
PY

echo "ALL FINAL EVALUATIONS COMPLETED"
