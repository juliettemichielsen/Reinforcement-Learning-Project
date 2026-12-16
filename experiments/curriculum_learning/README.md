# Curriculum Learning for Fault-Tolerant MAPPO

## Research Question

Does progressively increasing fault probability improve
cooperative transportation compared with constant fault exposure?

## Experimental Arms

| Arm | Episode fault probability |
|---|---|
| Healthy | 0% |
| Matched | 37.5% |
| Standard | 75% |
| Curriculum | 0%, 25%, 50%, 75% |

Each curriculum stage lasts 750,000 environment frames.
All four arms use the same pretrained baseline actor.

## Training Configuration

- Algorithm: MAPPO
- Robots: 4
- Training seeds: 201, 202, 203, 204, 205
- Frames per policy: 3,000,000
- Total final policies: 20
- Total final training frames: 60,000,000
- Parallel environments: 100
- PPO epochs: 8
- Learning rate: 0.0001
- Training horizon: 300
- Evaluation horizon: 900
- Hardware: NVIDIA GeForce RTX 5070 Ti
- Training device: CUDA
- Evaluation device: CPU

## Dependencies

Install the repository requirements and pandas:

    python -m pip install -r requirements.txt
    python -m pip install pandas

## Reproduction

Train all 20 policies:

    python -m experiments.curriculum_learning.train

Existing run directories are protected from overwriting.

Evaluate the final policies:

    python -m experiments.curriculum_learning.evaluate --phase full --seeds 201 202 203 204 205

Generate statistical tables and figures:

    python -m experiments.curriculum_learning.report

Run regression tests:

    python -m unittest discover -v

## Evaluation

All policies are evaluated on the same 400 holdout layouts
using four conditions:

- Healthy team
- One adversarial robot for 75 actions
- One adversarial robot for 150 actions
- Two adversarial robots for 75 actions

The final two conditions are unseen fault schedules.

The primary metric is mean capped delivery time averaged
across the two unseen fault schedules.

Paired 95% confidence intervals are calculated across
training seeds.

## Results

See ../../results/curriculum_learning/RESULTS.md.

Curriculum learning did not demonstrate a statistically
significant advantage over matched constant fault exposure.

The curriculum required 6.21 additional capped delivery
actions relative to the matched control. The paired 95%
confidence interval for actions saved was [-35.54, 23.12].

Actual faulty-agent exposure was approximately 3.01% for
curriculum and 3.10% for matched training.

## Limitations

- Shared pretrained actor initialization.
- Five training seeds.
- Development seed 201 reused in final evaluation.
- Nominal rather than exact matching of fault exposure.
- Evaluation limited to adversarial drive failures.
- Confidence intervals conditional on the fixed layout bank.
- Development experiments have unequal lifetime training budgets.
