# Dataset Curriculum Learning

Comparison of forward curriculum, reverse curriculum, matched random
training, and natural dataset sampling for cooperative MAPPO.

See [RESULTS.md](../../results/dataset_curriculum/RESULTS.md)
for the complete findings, statistical analysis, and figures.

## Implementation

- schedule.py: controlled mission scheduling
- train.py: curriculum-based MAPPO training
- evaluate.py: intermediate checkpoint evaluation
- verify_exposure.py: matched mission and fault exposure verification
- report.py: final performance analysis
- report_stages.py: intermediate checkpoint analysis
- plot.py: figure generation

## Requirements

Use the project's existing Python environment with PyTorch,
TorchRL, TensorDict, VMAS, NumPy, pandas, and Matplotlib.

Original experimental environment:

- Ubuntu 24.04
- Python 3.12.3
- PyTorch 2.14.1+cu130
- TorchRL 0.15.0
- TensorDict 0.15.6
- VMAS 1.5.2
- NVIDIA GeForce RTX 5070 Ti

Run commands from the repository root.

Required inputs:

- results/database/manifest.csv
- runs/baseline/policy.pt

## Training

The full experiment trains 48 policies.

Existing run directories are protected against overwriting.
To retrain, use a separate working copy or archive existing
run directories first.

```bash
for seed in 201 202 203; do
    for env in open doorway; do
        for robots in 4 8; do
            for arm in forward reverse matched natural; do
                python -m experiments.dataset_curriculum.train \
                    --env "$env" --robots "$robots" --arm "$arm" \
                    --run_name "dc_${env}_r${robots}_${arm}_s${seed}" \
                    --device cuda:0 --seed "$seed" --n_iters 200 \
                    --frames_per_round 10000 --num_epochs 20 \
                    || break 4
            done
        done
    done
done
```

## Final Test Evaluation

```bash
for seed in 201 202 203; do
    for env in open doorway; do
        for robots in 4 8; do
            for arm in forward reverse matched natural; do
                name="dc_${env}_r${robots}_${arm}_s${seed}"

                python -m experiments.database.run \
                    --who "$name" --split test \
                    --env "$env" --robots "$robots" \
                    --sample 48 --episodes 20 --device cuda:0 \
                    --out "results/dataset_curriculum/test/$name" \
                    || break 4
            done
        done
    done
done
```

## Held-Out Evaluation

```bash
for seed in 201 202 203; do
    for robots in 4 8; do
        for arm in forward reverse matched natural; do
            name="dc_doorway_r${robots}_${arm}_s${seed}"

            python -m experiments.database.run \
                --who "$name" --split heldout \
                --env doorway --robots "$robots" \
                --episodes 20 --device cuda:0 \
                --out "results/dataset_curriculum/heldout/$name" \
                || break 3
        done
    done
done
```

## Intermediate Checkpoint Evaluation

```bash
for seed in 201 202 203; do
    for env in open doorway; do
        for robots in 4 8; do
            for arm in forward reverse matched; do
                for stage in 1 2 3 4; do
                    name="dc_${env}_r${robots}_${arm}_s${seed}"

                    python -m experiments.dataset_curriculum.evaluate \
                        --who "$name" --stage "$stage" \
                        --split dev --env "$env" --robots "$robots" \
                        --sample 12 --episodes 20 --device cuda:0 \
                        --out "results/dataset_curriculum/stages/$name/stage${stage}" \
                        || break 5
                done
            done
        done
    done
done
```

## Analysis and Figures

All formal training checkpoints and evaluation CSVs are retained.
The following commands reproduce the analysis without retraining
or running additional simulations.

```bash
python -m experiments.dataset_curriculum.verify_exposure
python -m experiments.dataset_curriculum.report
python -m experiments.dataset_curriculum.report_stages
python -m experiments.dataset_curriculum.plot
```

Analysis reconstructs the original sampled mission sets so that
additional healthy twins do not bias primary success metrics.

## Tests

```bash
python -m unittest discover -s tests -v
python -m pip check
```

## Verified Experimental Scale

- 48 trained policies
- 95,040,000 training frames
- 192 intermediate checkpoints
- 72 final evaluation batches
- 144 intermediate checkpoint evaluation batches
- 139,680 formal evaluation episodes
- 103,680 primary evaluation episodes
- 36,000 additional healthy control episodes
- 49 passing project unit tests

Smoke tests and preliminary benchmarks are excluded from these totals.
