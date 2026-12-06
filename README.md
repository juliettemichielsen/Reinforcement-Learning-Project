# Robots That Cover for Broken Teammates

## Teacher and student experiments

Four robots learn to deliver a crate when a teammate's drive fails. With the same student training budget, students of longer-trained teachers delivered about 12 percentage points more often than direct MAPPO under two unfamiliar fault schedules. Healthy-only and fault-trained teachers produced similar gains. [Extended results and episode data](results/extended_training/RESULTS.md)

Open [Robot_Team_Recovery.html](docs/Robot_Team_Recovery.html) in a browser from a downloaded checkout to explore the illustrated briefing. GitHub's file view shows its source.

## Where to work

| Directory | What belongs here |
|---|---|
| [transport/](transport/) | The simulator, fault behavior, policies, training loop, and tools for evaluating or watching a team. |
| [experiments/](experiments/) | One folder per research question. Each contains its protocol and commands for training, evaluation, and reporting. |
| [tests/](tests/) | Checks for the simulator, teacher, student, and experiment design. |
| [runs/](runs/) | Baseline checkpoints you can load and watch. Study runners write their checkpoints and intermediate data under `position_study/`. |
| [results/](results/) | Published tables, figures, and episode data grouped by study. |
| [docs/](docs/) | The interactive illustrated briefing. |

### Find an experiment

| Question | Protocol and code | Findings |
|---|---|---|
| Can demonstrations teach the team to push from behind the crate? | [Demonstrations](experiments/demonstrations/) | [Teacher results](results/demonstrations/RESULTS.md) |
| Can a student learn that push from its own observations? | [Students](experiments/students/) | [Student versus direct training](results/students/RESULTS.md) |
| Do the teacher’s fault hints matter? | [Hint ablation](experiments/hint_ablation/) | [Hints on and off](results/hint_ablation/RESULTS.md) |
| Does the teacher need to experience failures? | [Teacher exposure](experiments/teacher_exposure/) | [Matched teacher comparison](results/teacher_exposure/RESULTS.md) |
| Does more teacher or student practice help? | [Extended training](experiments/extended_training/) | [Training budgets and direct controls](results/extended_training/RESULTS.md) |

Run commands from the repository root. With Python 3.12, you can install the dependencies, run the tests, and watch a saved policy.

```sh
python -m pip install -r requirements.txt
python -m unittest discover
python -m transport.watch --run baseline --n_faulty 1
```

To extend a study, start with its protocol and follow the commands in order. For a new comparison, add a sibling folder under `experiments/`. Reuse the shared seeds and reporting helpers in [protocol.py](experiments/protocol.py) and the checkpoint and training helpers in [training.py](experiments/training.py).

**ELEN E6885 Reinforcement Learning: Final Project**

## The idea

Four robots have to push a box into a green goal circle together. During
training, some robots are randomly "broken": they freeze, move randomly, or
push the box the wrong way. We want to know: can the healthy robots learn to
pick up the slack? 


## How the robots learn

- Each robot has the same small neural network (its "brain"). It looks at where
  the robot, the box and the goal are, and outputs which way to push.
- Robots earn **points** when the box moves toward the goal and lose points when
  it moves away. They get a small bonus for getting into position behind the box.
- They play thousands of games at once. After each round, moves that earned
  more points than expected become more likely, and bad moves less likely.
  This method is called **MAPPO** (Multi-Agent PPO).
- Broken robots ignore their brain, and we leave them out of the learning,
  since their moves weren't really chosen by the brain.

The game is built on [VMAS](https://github.com/proroklab/vectorizedmultiagentsimulator),
a fast multi-robot simulator, and its "Transport" task.

## Watch the robots

A window opens with an animation. Blue circles = robots, red X = broken robot,
square = box (turns green when it reaches the goal), green circle = goal.

**1. Before learning vs. after learning**
```
python -m transport.watch --policy random      # untrained robots: they flail, the box barely moves
python -m transport.watch --policy push        # simple hand-written rules: go behind the box, push
python -m transport.watch --run baseline       # trained robots: they learned this from points alone
```

**2. Break some robots**
```
python -m transport.watch --run baseline --n_faulty 1                           # one robot frozen
python -m transport.watch --run baseline --n_faulty 2                           # two frozen: slower, may not make it
python -m transport.watch --run baseline --n_faulty 1 --fault_mode random       # broken robot wanders around
python -m transport.watch --run baseline --n_faulty 1 --fault_mode adversarial  # broken robot pushes the box back
```

**3. Compare the two trained teams on the exact same situation**
```
python -m transport.watch --run baseline      --n_faulty 1 --seed 3
python -m transport.watch --run fault_trained --n_faulty 1 --seed 3
```

**4. Different layouts and longer episodes**
```
python -m transport.watch --run baseline --n_faulty 1 --seed 7                  # new starting positions
python -m transport.watch --run baseline --n_faulty 2 --steps 1000              # give a slow team more time
python -m transport.watch --run baseline --n_faulty 2 --seed 2 --steps 1000 --fault_mode adversarial
```

**5. Save a GIF (for slides or the report)**
```
python -m transport.watch --run baseline --n_faulty 1 --save demo.gif
```

Options you can mix (always put a space before each `--`):

| Option | What it does | Default |
| --- | --- | --- |
| `--run baseline` or `--run fault_trained` | Use a trained team | none (uses `--policy`) |
| `--policy random` or `--policy push` | Untrained or hand-written robots | `random` |
| `--n_faulty 0` to `3` | How many robots are broken | `0` |
| `--fault_mode frozen`, `random`, `adversarial` | How broken robots behave | `frozen` |
| `--seed 7` | Starting layout and which robot breaks (same seed = same scene) | `1` |
| `--steps 1000` | Maximum length of the animation | `300` |
| `--save demo.gif` | Save a GIF instead of opening a window | off |

## Train a team

```
python -m transport.train --p_fault 0    --run_name baseline        # no broken robots
python -m transport.train --p_fault 0.25 --run_name fault_trained   # 25% broken robots
```

Each run takes about 15 minutes on a 2-core CPU (faster on GPU). Progress prints
every iteration. The "success" column there is only a rough training number; use
`evaluate.py` for real results.

More experiments:

```
python -m transport.train --p_fault 0.25 --obs_faults --run_name fault_oracle      # robots know who is broken
python -m transport.train --p_fault 0.25 --no_mask    --run_name fault_nomask      # don't leave broken robots out of learning
python -m transport.train --p_fault 0.25 --seed 1     --run_name fault_trained_s1  # repeat with another seed
```

## Test a team

```
python -m transport.evaluate --runs baseline fault_trained
```

This creates `results/eval.csv` and `results/success_vs_faults.png`.


## Original baseline results (one run per condition, CPU)

| Broken robots | Trained without faults | Trained with faults |
| --- | --- | --- |
| 0 | 68% | 41% |
| 1 frozen | 52% | 25% |
| 2 frozen | 37% | 16% |
| 3 frozen | 14% | 6% |
| 1 pushing the wrong way | 9% | 8% |

Success = the box reached the goal within 300 steps, over 200 test games.
For comparison, simple hand-written rules get about 38% with nobody broken.

In this initial comparison, the fault-trained team delivered less often than the healthy-trained team. The five studies above follow up on this result.


## Task Difficulty and Generalization to Unseen Actuator Faults

Can a learned multi-agent policy recover when the physical difficulty of the task increases, or when the actuator fails in a way that was not encountered during training?

We extend the existing experiments using MAPPO ([Yu et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract.html)) and the VMAS Transport environment ([Bettini et al., DARS 2022](https://arxiv.org/abs/2207.03530)).

### Experiment 1 — Mass Sweep under Established Faults

We evaluate two frozen policy checkpoints:

- **Baseline MAPPO:** `runs/baseline`
- **Earlier fault-trained teacher:** `position_study/budget_3m/type_side_s201`

The earlier teacher was initialized from the nominal policy and trained with a balanced mixture of healthy, frozen, random-drive and opposing-drive episodes. Both policies are evaluated deterministically, with the teacher's fault hints disabled.

Using the existing `FaultyTransport` environment, we vary the crate mass across 10, 15, 20, 25 and 30 under four conditions:

| Condition | Affected robots | Fault duration |
|---|---:|---:|
| Healthy | 0 | 0 actions |
| Single-75 | 1 | 75 actions |
| Single-150 | 1 | 150 actions |
| Double-75 | 2 | 75 actions |

Each evaluation has a horizon of 900 actions. Initial layouts and affected robot identities are matched across the relevant conditions.

#### Experimental scale

| Parameter | Initial evaluation | Large-scale replication |
|---|---:|---:|
| Policy checkpoints | 2 | 2 |
| Crate masses | 5 | 5 |
| Layout seeds | 5 | 125 |
| Scenes per seed | 200 | 200 |
| Fault conditions | 4 | 4 |
| Total episodes | 40,000 | 1,000,000 |

Increasing crate mass from 10 to 30 reduces healthy delivery by action 300 from **67.85% to 21.74%** for baseline MAPPO and from **69.76% to 22.69%** for the earlier teacher.

The following results are averaged equally across the five crate masses in the 1M evaluation bank.

| Fault condition | Baseline delivery by 300 | Teacher delivery by 300 | Baseline fault delay | Teacher fault delay |
|---|---:|---:|---:|---:|
| Healthy | 40.42% | 41.86% | 0.00 | 0.00 |
| Single-75 | 32.48% | 33.73% | 47.30 | 48.65 |
| Single-150 | 20.86% | 22.13% | 104.54 | 103.58 |
| Double-75 | 24.58% | 25.42% | 100.01 | 103.87 |

Fault delay measures the additional capped delivery time relative to the healthy rollout on the same initial layout.

![Mass sweep — 1M episodes](results/task_difficulty/mass_1000000_episodes/mass_curves.png)

[40K results](results/task_difficulty/mass_40000_episodes/) |
[1M results](results/task_difficulty/mass_1000000_episodes/) |
[Mass sweep implementation](experiments/task_difficulty/mass_sweep.py)

### Experiment 2 — Stretch Experiment: Unseen Actuator Faults

Rather than overriding the affected robot's action with an opposing drive, we introduce partial loss of actuator effectiveness.

For one selected robot, the commanded action is multiplied by a gain during the first 150 actions:

- `alpha = 1.00`: healthy actuator
- `alpha = 0.75`: 25% loss of effectiveness
- `alpha = 0.50`: 50% loss of effectiveness
- `alpha = 0.25`: 75% loss of effectiveness

The degradation is applied after policy inference, without additional fault information or retraining. Full actuator effectiveness is restored after 150 actions.

This models partial loss of actuator effectiveness, a recognized problem in fault-tolerant robotic control ([Huang et al., 2025](https://doi.org/10.1002/asjc.3594)). It is also related to generalization under changing physical dynamics ([Peng et al., ICRA 2018](https://arxiv.org/abs/1710.06537)), although our experiment evaluates frozen policies rather than training with dynamics randomization.

Following a 256-episode implementation check, we conduct independent 40K and 1M evaluations using the same experimental design as the established-fault mass sweep.

| Actuator effectiveness | Baseline delivery by 300 | Teacher delivery by 300 | Baseline fault delay | Teacher fault delay |
|---|---:|---:|---:|---:|
| 100% | 40.42% | 41.86% | 0.00 | 0.00 |
| 75% | 38.36% | 39.94% | 9.84 | 9.59 |
| 50% | 36.09% | 37.84% | 20.89 | 19.93 |
| 25% | 33.86% | 35.95% | 29.99 | 27.43 |

*Results from the 1M evaluation, averaged equally across the five crate masses.*

Even at 25% actuator effectiveness, baseline MAPPO and the earlier teacher deliver **88.09% and 88.68%** of crates by action 900, respectively.

The 150-action opposing-drive fault produces approximately 3.5–3.8 times the capped delay of severe partial actuator degradation. Although the interventions have matched durations, they are not calibrated to equivalent physical severity.

![Established versus unseen actuator faults](results/task_difficulty/comparison_1000000_episodes/fault_comparison.png)

[Unseen actuator results](results/task_difficulty/unseen_actuator/) |
[40K comparison](results/task_difficulty/comparison_40000_episodes/COMPARISON.md) |
[1M comparison](results/task_difficulty/comparison_1000000_episodes/COMPARISON.md) |
[Implementation](experiments/task_difficulty/unverified_faults.py)

### Spatial Difficulty — Near versus Far Layouts

To investigate spatial difficulty, we divide each layout batch into two equally sized groups according to the initial Euclidean distance between the crate and the goal.

At mass 30, with one actuator operating at 25% effectiveness:

| Policy | Near delivery by 300 | Far delivery by 300 | Far delivery by 900 |
|---|---:|---:|---:|
| Baseline MAPPO | 34.27% | 0.00% | 74.51% |
| Earlier teacher | 36.45% | 0.00% | 75.74% |

This reveals a **deadline-dependent performance boundary**: a team that appears completely unsuccessful within 300 actions may still deliver most crates within 900 actions.

The near/far comparison is a descriptive stratification of initial layouts, rather than a randomized intervention on distance.

![Spatial difficulty — 1M episodes](results/task_difficulty/comparison_1000000_episodes/distance_curves.png)

### Large-Scale Replication

Across both fault mechanisms, we evaluate **2,080,000 episodes**, excluding the pilots.

The 1M evaluation banks contain 25 times as many scenes per condition as the corresponding 40K banks.

| Mean absolute difference between 40K and 1M | Established faults | Unseen actuator faults |
|---|---:|---:|
| Delivery by 300 | 0.72 pp | 0.82 pp |
| Delivery by 900 | 0.48 pp | 0.47 pp |
| Capped fault delay | 4.20 actions | 2.03 actions |

These results demonstrate empirical stability across separate evaluation banks for the two selected checkpoints. Matched healthy controls are repeated across mechanisms; the 2.08M evaluation records are not independent training runs.

[Replication data](results/task_difficulty/replication_40k_vs_1m.csv) |
[Full experimental results](results/task_difficulty/RESULTS.md) |
[Experiment code](experiments/task_difficulty/)

### Future Extension — Generalization of Teacher-to-Student Recovery

Lei's [extended-training experiments](results/extended_training/RESULTS.md) demonstrate that students of longer-trained teachers improve delivery performance relative to direct MAPPO. However, the additional benefit specifically attributable to teacher fault exposure remains uncertain.

Our [archived distance analysis](results/task_difficulty/distance/contrasts.csv) finds that the difference in the estimated student benefit of teacher fault exposure between far and near layouts is 0.9 actions, with a paired 95% confidence interval of [-28.7, 30.4].

The natural extension is to evaluate:

- Students of healthy-only teachers
- Students of fault-exposed teachers
- Direct MAPPO students

Using the five matched training seeds (201–205), we would retain identical student training budgets, crate masses, initial layouts, affected robots and actuator gains.

The objective is to determine whether teacher-guided learning transfers recovery behavior that generalizes to previously unseen actuator failures, rather than only improving nominal crate handling.

Policy distillation ([Rusu et al., ICLR 2016](https://arxiv.org/abs/1511.06295)) provides additional background for this teacher-student research direction.

The evaluation scripts already support `--extended-seeds`. Completing this extension requires the saved teacher/student checkpoints and statistical comparisons across independent training seeds.

### References

1. Yu et al. (2022). [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955). NeurIPS.
2. Bettini et al. (2022). [VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning](https://arxiv.org/abs/2207.03530). DARS.
3. Huang et al. (2025). [Learning estimator-based fault-tolerant control for robot manipulators with partial loss of actuator effectiveness](https://doi.org/10.1002/asjc.3594). Asian Journal of Control.
4. Peng et al. (2018). [Sim-to-Real Transfer of Robotic Control with Dynamics Randomization](https://arxiv.org/abs/1710.06537). ICRA.
5. Rusu et al. (2016). [Policy Distillation](https://arxiv.org/abs/1511.06295). ICLR.