#!/usr/bin/env bash

set -euo pipefail

ROOT="results/dataset_curriculum_v2"

mkdir -p "$ROOT"/{training_logs,eval_logs,test,heldout,completed}

ARMS=(natural matched forward reverse optimized)

echo "PIPELINE STARTED: $(date)"

# PHASE 1: TRAINING

for seed in {201..207}; do
    for robots in 4 8; do
        for arm in "${ARMS[@]}"; do

            name="dcv2_doorway_r${robots}_${arm}_s${seed}"

            if [[ -f "$ROOT/completed/${name}_train" ]]; then
                echo "SKIPPING COMPLETED TRAINING: $name"
                continue
            fi

            echo "TRAINING: $name | $(date)"

            python -m experiments.dataset_curriculum_v2.train \
                --env doorway \
                --robots "$robots" \
                --arm "$arm" \
                --run_name "$name" \
                --device cuda:0 \
                --seed "$seed" \
                --n_iters 200 \
                --frames_per_round 10000 \
                --num_epochs 20 \
                --entropy_coef 0.003 \
                > "$ROOT/training_logs/$name.log" 2>&1

            python - "$name" <<'PY'
import sys
from pathlib import Path
import pandas as pd

p = Path("runs") / sys.argv[1]

log = pd.read_csv(p / "log.csv")
missions = pd.read_csv(p / "missions.csv")

assert len(log) == 200
assert len(missions) == 200
assert log.frames.iloc[-1] == 1980000
assert (p / "policy.pt").stat().st_size > 0

for stage in range(1, 5):
    assert (p / f"policy_stage{stage}.pt").stat().st_size > 0

print("TRAINING VERIFIED:", p.name)
PY

            touch "$ROOT/completed/${name}_train"

        done
    done
done

echo "ALL TRAINING COMPLETE: $(date)"

# PHASE 2: EVALUATION

for split in test heldout; do
    for seed in {201..207}; do
        for robots in 4 8; do
            for arm in "${ARMS[@]}"; do

                name="dcv2_doorway_r${robots}_${arm}_s${seed}"

                if [[ -f "$ROOT/completed/${name}_${split}" ]]; then
                    echo "SKIPPING COMPLETED EVALUATION: $name $split"
                    continue
                fi

                echo "EVALUATING: $name $split | $(date)"

                extra=()

                if [[ "$split" == "test" ]]; then
                    extra+=(--sample 48)
                fi

                python -m experiments.database.run \
                    --who "$name" \
                    --split "$split" \
                    --env doorway \
                    --robots "$robots" \
                    --episodes 20 \
                    --device cuda:0 \
                    --out "$ROOT/$split/$name" \
                    "${extra[@]}" \
                    > "$ROOT/eval_logs/${name}_${split}.log" 2>&1

                python - "$ROOT/$split/$name" "$split" <<'PY'
import sys
from pathlib import Path
import pandas as pd

p = Path(sys.argv[1])
split = sys.argv[2]

episodes = pd.read_csv(p / "episodes.csv")
summary = pd.read_csv(p / "summary.csv")

assert len(episodes[episodes.split == split]) >= 960
assert len(summary[summary.split == split]) >= 48
assert "fault_cost_started" in summary.columns

print("EVALUATION VERIFIED:", p)
PY

                touch "$ROOT/completed/${name}_${split}"

            done
        done
    done
done

echo "ALL EVALUATION COMPLETE: $(date)"

# PHASE 3: STATISTICAL ANALYSIS

python -m experiments.dataset_curriculum_v2.report

echo "PIPELINE COMPLETE: $(date)"
