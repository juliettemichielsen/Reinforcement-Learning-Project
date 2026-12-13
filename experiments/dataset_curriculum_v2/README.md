# Dataset Curriculum Learning V2

## Research question

Does the temporal ordering of fault exposure during MAPPO
training improve multi-robot cooperative transport robustness
under a fixed training budget?

## Training methods

Five training methods are compared:

| Method | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Overall |
|---|---:|---:|---:|---:|---:|
| Natural | Random | Random | Random | Random | 91.14% observed |
| Matched | Shuffled | Shuffled | Shuffled | Shuffled | 37.5% |
| Forward | 0% | 24% | 50% | 76% | 37.5% |
| Reverse | 76% | 50% | 24% | 0% | 37.5% |
| Optimized | 16% | 30% | 44% | 60% | 37.5% |

Each stage contains 50 training rounds.

Natural samples uniformly from the training mission database.
Matched randomly orders the same mission occurrences used by
the controlled curricula.

Forward gradually increases fault exposure. Reverse reverses
the forward schedule. Optimized uses a nonzero initial fault
exposure and retains more healthy practice in the final stage.

The optimized schedule is a proposed alternative, not an
empirically established optimum.

The four controlled methods share exactly the same mission
occurrences and associated simulation seeds within each
training seed and robot configuration. Only their ordering
differs.

## Experimental design

- Environment: doorway cooperative transport.
- Team sizes: 4 and 8 robots.
- Training seeds: 201 through 207.
- Five methods, two team sizes, seven seeds.
- Total trained policies: 70.
- Training data: patched database manifest containing 8,352 rows.
- Training missions per doorway team size: 792.
- Initialization: shared pretrained baseline actor.
- Critic and optimizer initialized for each training run.

## Standardized hyperparameters

| Parameter | Value |
|---|---|
| Algorithm | MAPPO |
| Training rounds | 200 |
| Parallel environments | 33 |
| Episode horizon | 300 |
| Frames per round | 9,900 |
| Frames per model | 1,980,000 |
| PPO epochs | 20 |
| Minibatch size | 1,000 |
| Learning rate | 0.0001 |
| Entropy coefficient | 0.003 |
| Discount factor | 0.99 |
| GAE lambda | 0.9 |
| PPO clipping epsilon | 0.2 |
| Reward scaling | 0.1 |
| Hidden dimension | 256 |
| Gradient clipping | 1.0 |

## Evaluation protocol

Evaluation uses deterministic policy actions and fixed mission
identities across methods and training seeds within each team
size.

Each mission is evaluated over 20 episodes.

For each model:

- Test: 48 sampled missions plus required healthy controls.
- Test total: 41 faulty and 33 healthy missions.
- Test episodes: 1,480.
- Held-out: all 48 held-out faulty missions.
- Held-out controls: 16 corresponding healthy test missions.
- Held-out episodes including controls: 1,280.

Overall test success includes the added healthy controls.
Held-out success excludes healthy controls from the test split.

The primary metric is unconditional delivery success on assigned
faulty test missions, regardless of whether a scheduled fault
actually activates.

Failed deliveries receive a capped delivery time of 301 steps.

Fault cost measures the success-rate reduction relative to
corresponding healthy missions.

## Statistical protocol

The primary comparison is optimized versus exposure-matched
randomized training on faulty test mission success.

The seven training seeds are the statistical units.
Robot configurations are weighted equally in pooled comparisons.

Paired t-tests, paired Cohen's dz and ordinary 95% confidence
intervals are reported.

The expanded exploratory analysis contains 215 secondary
comparisons, corrected using Holm and Bonferroni procedures.
The primary comparison is evaluated separately.

## Computational workload

- 70 trained models.
- 14,000 training rounds.
- 138,600,000 training frames.
- 280 intermediate checkpoints.
- 140 final evaluation jobs.
- 103,600 test evaluation episodes.
- 89,600 held-out evaluation episodes including healthy controls.
- 193,200 total evaluation episodes.
- Approximately 29 hours and 35 minutes of computation.

Hardware: NVIDIA GeForce RTX 5070 Ti, Ubuntu Linux.

## Reproduction

From the repository root, activate the project Python environment.
Install the project dependencies and SciPy.

Run the complete training and evaluation pipeline:

    bash experiments/dataset_curriculum_v2/run_all.sh

Existing completed runs are skipped using completion markers.
Incomplete training directories must be moved aside before
restarting an interrupted run.

Regenerate analysis and figures from existing artifacts:

    python -m experiments.dataset_curriculum_v2.report
    python -m experiments.dataset_curriculum_v2.statistics
    python -m experiments.dataset_curriculum_v2.plot_final
    python -m experiments.dataset_curriculum_v2.final_report

## Results

See [RESULTS.md](../../results/dataset_curriculum_v2/RESULTS.md)
for the final results and statistical interpretation.

## Limitations

- Seven training seeds provide limited statistical power.
- Nonsignificant results do not establish equivalence.
- Previous experiments informed the V2 design and environment
  selection; evaluation splits are not entirely untouched.
- Team-size comparisons are exploratory.
- Team size changes more than redundancy alone.
- Natural training differs from controlled methods in total
  fault exposure and mission sampling.
- Assigned fault exposure is not identical to realized faulty
  agent-time exposure.
- Fault activation can depend on policy behavior.
- Identical mission seeds do not guarantee identical trajectories
  after policies take different actions.
- Training losses and success rates are not independent
  validation measurements.
- Conclusions are limited to the tested doorway environments,
  initialization, training budget and curriculum schedules.
