# Dataset Curriculum Learning V3

**Author:** William Deng (wd2341)

ELEN E6885 Reinforcement Learning — Final Group Project

## Objective

Investigate whether the ordering of healthy and faulty training missions
improves the fault tolerance of decentralized MAPPO policies for
cooperative robotic transport.

## Experimental Design

- Environment: doorway cooperative transport.
- Team sizes: four and eight robots.
- Training seeds: 201–207.
- Five training methods.
- 70 independently fine-tuned policies.
- 800 training rounds per policy.
- 9,900 environment frames per round.
- 7.92 million frames per policy.
- 554.4 million total training frames.
- Common pretrained actor initialization.

### Training Methods

| Method | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---:|---:|---:|---:|
| Natural | Dataset distribution | Dataset distribution | Dataset distribution | Dataset distribution |
| Matched | Randomized | Randomized | Randomized | Randomized |
| Forward | 0% | 25% | 50% | 75% |
| Reverse | 75% | 50% | 25% | 0% |
| Optimized | 15% | 30% | 45% | 60% |

Each stage contains 200 rounds. The four controlled methods use
exactly 300 faulty and 500 healthy training rounds per policy,
with identical mission-occurrence multisets and paired simulation
seeds within each team-size and training-seed group.

Natural training samples the original dataset distribution and
therefore does not control total fault exposure.

The optimized schedule is a proposed fault-floor curriculum,
not a demonstrated globally optimal schedule.

## Hyperparameters

| Parameter | Value |
|---|---:|
| Algorithm | MAPPO |
| Learning rate | 0.0001 |
| PPO epochs | 20 |
| Minibatch size | 1,000 |
| Discount factor | 0.99 |
| GAE lambda | 0.90 |
| PPO clipping | 0.20 |
| Entropy coefficient | 0.003 |
| Reward scale | 0.10 |
| Hidden dimension | 256 |
| Gradient clipping | 1.0 |
| Parallel environments per policy | 33 |
| Episode horizon | 300 |
| Training device | CPU |
| Concurrent training workers | 24 |
| Checkpoint interval | 50 rounds |

## Evaluation

Final policies were evaluated on test and held-out missions.
All 17 round checkpoints were evaluated on a fixed development panel.

A separate exploratory analysis selected each policy's best
development checkpoint and evaluated it on the same test and
held-out missions as the final policy.

The complete experiment contains 672,000 evaluation episodes,
including healthy control episodes.

## Reproduction

Run from the repository root with the project environment activated.

Training:

    python -m experiments.dataset_curriculum_v3.train_all

Final and development evaluation:

    python -m experiments.dataset_curriculum_v3.evaluate_all

Main statistical analysis and figures:

    bash experiments/dataset_curriculum_v3/postprocess.sh

Selected-checkpoint evaluation, using the saved selection manifest:

    python -m experiments.dataset_curriculum_v3.evaluate_selected
    python -m experiments.dataset_curriculum_v3.compare_selected
    python -m experiments.dataset_curriculum_v3.plot_selected

Training and evaluation require substantial computational resources.
The worker count can be adjusted for machines with fewer CPU cores
or less available memory.

## Results

See [RESULTS.md](../../results/dataset_curriculum_v3/RESULTS.md)
for detailed findings, statistical comparisons, limitations and figures.

## Main Findings

1. Curriculum ordering did not demonstrate a statistically reliable
   final-performance advantage under the tested conditions.
2. Eight-robot teams substantially outperformed four-robot teams
   in faulty test and held-out missions.
3. Extended training exhibited empirical performance degradation.
4. Development-based checkpoint selection significantly improved
   pooled faulty test capped delivery time and four-robot faulty
   test success after Holm correction.

The original fixed-budget comparisons remain the primary results.
Checkpoint-selection findings are reported separately as exploratory.

## Experimental Limitations

- Seven independent training seeds per method and team size.
- Shared pretrained actor initialization.
- Repeated use of evaluation splits across experiment versions.
- Limited fixed development panel.
- Natural training has a different total fault exposure.
- V2-to-V3 comparisons change training duration, curriculum stage
  duration and computational device.
- No mathematical convergence or causal overfitting claim.
- Checkpoint identity was not recorded using evaluation-time hashes.
