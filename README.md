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
| How sensitive are trained teams to random angular errors and fault onset? | [Model-random](experiments/model_random/) | [102,000-case comparison](results/model_random/noise_102000_episodes/analysis/COMPARISON.md) |
| Does physical phase and noise persistence affect recovery? | [Stage-noise](experiments/model_random/stage_noise.py) | [Combined stage analysis and doorway comparison](results/model_random/stage_noise/combined_1000_30000/COMBINED_ANALYSIS.md) |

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

---

## Model-random: Directional Uncertainty and Phase-Dependent Recovery

Branch: `changyoon/model-random`

### Motivation

Four robots must cooperatively transport a crate to a goal. Previous
experiments investigate whether healthy robots can compensate for a teammate
that freezes, moves randomly, or pushes in an opposing direction.

We investigate a complementary question:

**Can a cooperative multi-agent policy recover when a robot intends to
cooperate, but its physical action is executed in an uncertain direction?**

Rather than replacing the intended action entirely, we introduce controlled
angular perturbations that preserve the magnitude of the robot's force.
We then investigate how the timing and temporal persistence of these
perturbations affect cooperative recovery.

Our investigation proceeds from clock-based fault onset to physical
task milestones and, finally, a comparison with the team's doorway study.

### Experimental progression

| Experiment | Research question | Evaluation cases |
|---|---|---:|
| Model-random pilot | Directional noise versus random-force replacement | 544 |
| Model-random full | Angular intensity, onset and crate mass | 102,000 |
| Stage-noise pilot | Physical stage and temporal persistence | 1,000 |
| Stage-noise full | Replication on fresh layout seeds | 30,000 |
| Combined analysis | Pilot/full comparison and doorway context | Completed |
| Doorway-noise extension | Geometry-dependent directional uncertainty | Future work |

**Total: 133,544 scheduled evaluation cases.**

The evaluation count includes healthy controls and milestone-ineligible
cases. Conditions reuse matched initial scenes, so these cases should not
be interpreted as independent statistical observations.

All completed experiments evaluate existing trained checkpoints without
additional policy training.

---

### 1. Mathematical formulation

#### 1.1 Cooperative reinforcement learning

Let $`s_t`$ denote the environment state, $`o_t^{(i)}`$ the local observation
of robot $`i`$, and $`a_t^{(i)}`$ its intended action.

The cooperative learning objective is

```math
J(\phi) = \mathbb E_{\pi_\phi,P} \left[ \sum_{t=0}^{H-1}\gamma^t r_t \right],
```

where $`\pi_\phi`$ is the parameterized policy, $`P`$ is the environment
transition kernel and $`\gamma`$ is the discount factor.

The existing policies are trained using Multi-Agent Proximal Policy
Optimization (MAPPO), following
[Yu et al. (2022)](https://arxiv.org/abs/2103.01955).

In this study, the policy parameters are fixed. We investigate robustness
by modifying the physical action experienced by the environment rather
than modifying the training algorithm.

#### 1.2 Directional actuator noise

Let

```math
a_t^{(i)} = \begin{pmatrix} a_x\\ a_y \end{pmatrix}
```

be the intended two-dimensional force of robot $`i`$.

For the selected faulty robot $`v`$, define

```math
\widetilde a_t^{(v)} = R(\varepsilon_t)a_t^{(v)},
```

where

```math
R(\varepsilon_t) = \begin{pmatrix} \cos\varepsilon_t & -\sin\varepsilon_t\\ \sin\varepsilon_t & \cos\varepsilon_t \end{pmatrix}, \qquad \varepsilon_t\sim\mathcal{U}(-\theta,\theta).
```

Since the rotation matrix satisfies

```math
R^\top R=I,
```

we obtain

```math
\|\widetilde a_t^{(v)}\|_2 = \|a_t^{(v)}\|_2.
```

Thus, the perturbation preserves force magnitude at the action-injection
point while introducing uncertainty in its direction.

This distinguishes three mechanisms:

| Fault mechanism | Magnitude | Direction |
|---|---|---|
| Actuator-strength degradation | Modified | Preserved |
| Directional noise | Preserved | Perturbed |
| Random-force replacement | Replaced | Replaced |

This distinction is motivated by
[Tessler, Efroni and Mannor (2019)](https://proceedings.mlr.press/v97/tessler19a.html),
who investigate robustness to uncertainty in executed actions.

Our experiment uses bounded stochastic rotation and fixed-policy
evaluation rather than their robust training algorithms.

#### 1.3 Expected action under angular uncertainty

For independently sampled angular noise,

```math
\mathbb{E}[\widetilde a\mid a] = \frac{1}{2\theta} \int_{-\theta}^{\theta} R(e)a\,de = \frac{\sin\theta}{\theta}a.
```

Consequently, angular noise can retain useful directional information
even when the executed action is substantially corrupted.

| Angular bound | Expected retained action component |
|---|---:|
| ±15° | 98.86% |
| ±45° | 90.03% |
| ±90° | 63.66% |

For symmetric random-force replacement, the expected replacement
force is zero independently of the intended action.

This difference motivates the hypothesis that bounded directional
noise may be less disruptive than complete random-force replacement.

The expectation formula applies to fresh independent angles; a
persistent angular offset may become correlated with future policy
actions through the environment dynamics.

#### 1.4 Perturbed transition dynamics

Let $`\mathbf a`$ denote the joint action of all four robots and let
$`\mathcal R_v(e)`$ rotate only the action of robot $`v`$.

During an active fault with independently sampled angular noise, the
induced transition kernel is

```math
P_\theta(ds'\mid s,\mathbf a,v) = \frac{1}{2\theta} \int_{-\theta}^{\theta} P(ds'\mid s,\mathcal R_v(e)\mathbf a)\,de.
```

The learning policy is unchanged, but uncertainty is introduced at the
interface between the policy and the physical environment.

For time-dependent or persistent faults, the fault schedule and held
angle can be included in an augmented environment state.

---

### 2. Experiment I: Model-random

The first experiment distinguishes randomness in action direction from
randomness in fault onset.

#### Experimental design

| Parameter | Values |
|---|---|
| Policies | `baseline`, `type_side_s201` |
| Team size | Four robots |
| Number of affected robots | One |
| Crate mass | 10, 20, 30 |
| Angular noise | ±15°, ±45°, ±90° |
| Comparison | Random-force replacement |
| Fault duration | 75 actions |
| Delivery deadline | 300 actions |
| Full evaluation horizon | 900 actions |

Fault onset is defined relative to the action index:

| Onset schedule | Active fault window |
|---|---|
| Early | Actions 0–74 |
| Middle | Actions 75–149 |
| Late | Actions 150–224 |
| Random | Uniformly sampled onset between 0 and 150, followed by 75 actions |

The angular noise is independently resampled on every affected action.

The complete design contains 17 conditions:

- One healthy control.
- Twelve directional-noise conditions.
- Four random-force replacement conditions.

#### Pilot evaluation: 544 cases

The pilot evaluates two policies, one crate mass and 16 matched scenes
per condition.

```math
2\times17\times16=544.
```

For early ±90° noise, the pilot produces the following capped delays:

| Policy | Directional noise | Random replacement |
|---|---:|---:|
| Baseline | 7.69 | 23.38 |
| Type-side | 4.50 | 24.38 |

The preliminary results motivate a larger evaluation on fresh layouts.

[Pilot results](results/model_random/noise_544_episodes/analysis/COMPARISON.md)

#### Full evaluation: 102,000 cases

The larger experiment evaluates two policies, three crate masses,
17 conditions, five layout seeds and 200 scenes per seed.

```math
2\times3\times17\times5\times200=102000.
```

To quantify recovery, let $`T^H`$ and $`T^F`$ denote the first delivery
times in the matched healthy and faulted rollouts. With horizon $`H`$,
define the capped delivery delay

```math
\Delta_H = \min(T^F,H)-\min(T^H,H).
```

Positive delay indicates impairment relative to the healthy control.

We additionally report delivery by action 300 and at-risk delay for
scenes that remain unfinished at fault onset.

#### Results: early ±90° directional noise

| Policy | Mass | Healthy success | Directional success | Replacement success | Directional delay | Replacement delay |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 10 | 66.4% | 64.1% | 62.3% | 11.13 | 16.99 |
| Baseline | 20 | 35.6% | 34.0% | 30.6% | 8.98 | 23.48 |
| Baseline | 30 | 22.1% | 21.6% | 18.6% | 6.43 | 19.25 |
| Type-side | 10 | 69.5% | 66.8% | 64.5% | 5.21 | 16.55 |
| Type-side | 20 | 35.4% | 35.1% | 32.4% | 4.90 | 16.00 |
| Type-side | 30 | 22.5% | 22.0% | 20.6% | 6.07 | 14.24 |

Success is measured by action 300. Delivery delay is capped at action 900.

![Directional-noise sensitivity](results/model_random/noise_102000_episodes/analysis/direction_sensitivity.png)

![Fault-onset timing](results/model_random/noise_102000_episodes/analysis/fault_timing.png)

Across all six policy–mass combinations, early ±90° directional noise
produces less capped delivery delay than complete random replacement.

This result is consistent with the mathematical observation that
bounded rotation retains useful directional information.

However, the comparisons are descriptive results for fixed checkpoints.
They do not establish a general training advantage.

[Full model-random analysis](results/model_random/noise_102000_episodes/analysis/COMPARISON.md)

---

### 3. Experiment II: Stage-noise

#### Motivation

A fixed clock time does not necessarily correspond to the same physical
phase across different initial layouts.

For example, at action 75, one team may already be transporting the crate,
while another team is still establishing contact.

We therefore replace clock-based onset with onset determined by physical
milestones in matched healthy reference trajectories.

#### Physical task stages

Let $`d(t)`$ denote the crate-to-goal distance. Define normalized progress:

```math
q(t) = 1-\frac{d(t)}{d(0)}.
```

| Stage | Definition |
|---|---|
| Approach | Action 0 |
| Contact | First overlap between the selected robot and the crate |
| Mid-transport | First attainment of 50% distance progress |
| Near goal | First attainment of 80% distance progress |

The milestones are identified on the healthy reference trajectory and
used to schedule the perturbation in the matched faulted rollout.

A scene is eligible only if the milestone is reached before delivery
and leaves sufficient time for the 300-action recovery observation window.

#### Temporal persistence

Independent directional noise represents rapid fluctuations in the
actuator direction. A more persistent fault may instead introduce
a stable misalignment over several consecutive actions.

Let $`B`$ be the number of actions for which an angular perturbation
remains fixed. During the 75-action burst,

```math
\varepsilon_{\tau+r} = \theta z_{\lfloor r/B\rfloor}, \qquad z_k\overset{\mathrm{iid}}{\sim}\mathcal{U}(-1,1), \qquad 0\le r<75.
```

| Hold length | Interpretation |
|---:|---|
| 1 action | Independent angular jitter |
| 15 actions | Temporarily persistent misalignment |
| 75 actions | Fixed misalignment throughout the fault burst |

The nominal fault duration remains 75 actions for all conditions.
Actual exposure may be shorter if delivery occurs first.

By varying the hold length while keeping the angular bound and
prescribed duration fixed, we isolate the effect of temporal persistence.

#### Evaluation design

| Parameter | Values |
|---|---|
| Policies | `baseline`, `type_side_s201` |
| Crate mass | 10 |
| Angular noise | ±45°, ±90° |
| Physical stages | Approach, contact, 50% progress, 80% progress |
| Hold lengths | 1, 15, 75 actions |
| Fault duration | 75 actions |
| Evaluation horizon | 900 actions |
| Post-onset observation window | 300 actions |

The design contains 25 conditions:

```math
1+4\times2\times3=25.
```

The pilot evaluates 20 scenes per condition and policy:

```math
2\times25\times20=1000.
```

The full study evaluates five fresh layout seeds with 120 scenes each:

```math
2\times25\times5\times120=30000.
```

#### Recovery metrics

For an eligible onset $`\tau`$, the capped recovery delay is

```math
D_\tau = \min(T^F,\tau+300) - \min(T^H,\tau+300).
```

We also measure progress deficits relative to the healthy reference:

```math
L(r) = q^H(\tau+r)-q^F(\tau+r).
```

The progress deficit is measured at the end of the burst ($`r=75`$)
and after another 75 actions of recovery ($`r=150`$).

The analysis distinguishes stage-specific eligible scenes from
common eligible scenes that reach all four physical milestones.

This avoids comparing different stage populations without accounting
for milestone eligibility.

[Stage-noise pilot results](results/model_random/stage_noise/stage_1000_episodes/analysis/COMPARISON.md)

[Full stage-noise results](results/model_random/stage_noise/stage_30000_episodes/analysis/COMPARISON.md)

---

### 4. Experiment III: Combined stage-noise analysis

The pilot suggested that temporally persistent angular faults might
be especially disruptive during mid-transport.

However, only three scenes per policy were eligible for all four
milestones in the pilot. We therefore evaluate the same hypothesis
on a larger, independent layout bank.

#### Persistent misalignment versus independent jitter

The following table compares a 75-action hold against a one-action
hold, both under ±90° angular noise.

Positive values indicate additional impairment from persistence.

| Policy | Stage | Pilot extra delay | Full extra delay | Full 95% interval |
|---|---|---:|---:|---|
| Baseline | Approach | 0.00 | -0.64 | [-2.01, 0.73] |
| Baseline | Contact | -4.67 | -0.13 | [-7.05, 6.78] |
| Baseline | 50% progress | 2.33 | 3.58 | [-10.44, 17.61] |
| Baseline | 80% progress | 2.00 | -0.26 | [-0.83, 0.31] |
| Type-side | Approach | 0.00 | 0.20 | [-1.06, 1.46] |
| Type-side | Contact | 2.33 | 0.08 | [-4.59, 4.75] |
| Type-side | 50% progress | 13.00 | 4.52 | [-1.23, 10.27] |
| Type-side | 80% progress | 0.67 | 0.46 | [-0.46, 1.38] |

The full common-eligible sample consists of 72/600 baseline scenes
and 74/600 type-side scenes.

The reported intervals are calculated from five layout-seed means,
not from all nominal rollout cases.

![Pilot and full persistence comparison](results/model_random/stage_noise/combined_1000_30000/persistence_replication.png)

![Milestone eligibility](results/model_random/stage_noise/combined_1000_30000/eligibility_replication.png)

#### Interpretation

The mid-transport persistence effect remains positive in the
75-action hold comparison for both policies, but all reported
confidence intervals include zero.

The pilot's large effects for the 15-action hold did not consistently
replicate:

| Policy | Pilot extra delay at 50% progress | Full extra delay | Full 95% interval |
|---|---:|---:|---|
| Baseline | 37.00 | 2.92 | [-3.75, 9.58] |
| Type-side | 30.00 | -1.53 | [-6.73, 3.66] |

We therefore do not claim a statistically established monotonic
relationship between noise persistence and recovery difficulty.

This illustrates the importance of validating small-sample observations
on larger, independent evaluation banks.

The results also show why later-stage comparisons require explicit
eligibility analysis: many trajectories do not reach the later milestones.

[Combined stage-noise report](results/model_random/stage_noise/combined_1000_30000/COMBINED_ANALYSIS.md)

---

### 5. Relationship to the doorway experiments

Juliette's doorway study investigates cooperative transport under
spatial restrictions.

While the open-floor environment allows robots to approach and push
the crate from multiple directions, a doorway imposes a geometric
constraint on the transport trajectory.

The doorway study compares straight-line and path-based reward functions.

#### Healthy-team doorway reference

| Door width | Straight-line reward | Path reward | Gain |
|---:|---:|---:|---:|
| 0.90 | 63.75% | 70.50% | +6.75 pp |
| 0.60 | 42.75% | 53.50% | +10.75 pp |
| 0.45 | 32.25% | 38.25% | +6.00 pp |

The reference values are averaged across four mirrored layouts.

![Doorway difficulty and reward comparison](results/model_random/stage_noise/combined_1000_30000/juliette_doorway_reference.png)

Source: [Juliette's doorway experiment](https://github.com/juliettemichielsen/Reinforcement-Learning-Project/tree/40e2dc8211a293b49ef1a331a431d24690236060)

#### Connection to directional uncertainty

Our study changes the precision of the executed action, whereas the
doorway study changes the precision required by the task.

These experiments address complementary aspects of cooperative recovery:

| Study | Primary question |
|---|---|
| Discrete fault experiments | Can the team recover from a broken teammate? |
| Recovery demonstrations | Can recovery behavior be improved through training? |
| Model-random | How does action-direction uncertainty affect recovery? |
| Stage-noise | How do physical phase and temporal persistence affect recovery? |
| Doorway study | How does geometric restriction affect transport? |

A narrow doorway may reduce the range of useful force directions.
This motivates investigating whether spatial restrictions amplify
sensitivity to angular perturbations.

The existing doorway results are an external reference. They use
different policies and evaluation conditions and do not establish
a joint doorway-noise effect.

#### Future work: Doorway-noise interaction

The next experiment will introduce magnitude-preserving angular
noise before, during and after doorway crossing.

For doorway width $`w`$, physical stage $`s`$ and hold length $`B`$,
let $`D(w,s,B)`$ denote the matched fault-induced delay.

A proposed geometry-dependent impairment measure is

```math
I(s,B) = D(0.60,s,B)-D(0.90,s,B).
```

A positive value would indicate greater additional noise-induced
delay at the narrower doorway.

The comparison will require jointly eligible scenes at both
doorway widths.

This extension is not included in the completed evaluation count.

---

### 6. Reproduce the experiments

All commands should be executed from the repository root.

The experiments use the existing policy checkpoints:

- `runs/baseline`
- `position_study/budget_3m/type_side_s201`

The baseline policy was trained without faults. The type-side policy
is a fault-aware teacher evaluated with privileged fault hints masked.

The comparison concerns fixed policies, not matched training seeds
or a teacher-to-student distillation experiment.

#### Model-random pilot

```sh
python -m experiments.model_random.evaluate \
  --masses 10 \
  --layouts 951501 \
  --episodes 16 \
  --horizon 300
```

#### Model-random full evaluation

```sh
python -m experiments.model_random.evaluate \
  --masses 10 20 30 \
  --layouts 951519 951537 951553 951571 951589 \
  --episodes 200 \
  --horizon 900
```

#### Model-random analysis

```sh
python -m experiments.model_random.compare_analysis \
  --episodes 544 102000
```

#### Stage-noise pilot

```sh
python -m experiments.model_random.stage_noise \
  --layouts 971501 \
  --episodes 20 \
  --horizon 900
```

#### Stage-noise full evaluation

```sh
python -m experiments.model_random.stage_noise \
  --layouts 971519 971537 971553 971571 971589 \
  --episodes 120 \
  --horizon 900
```

#### Stage-noise analysis

```sh
python -m experiments.model_random.stage_analysis \
  --episodes 1000 30000
```

#### Import Juliette's doorway reference

```sh
git fetch origin

mkdir -p results/model_random/collaborators/juliette

git show 40e2dc8211a293b49ef1a331a431d24690236060:results/scenarios/doorway_door_healthy.csv \
  > results/model_random/collaborators/juliette/doorway_healthy.csv

git show 40e2dc8211a293b49ef1a331a431d24690236060:results/scenarios/doorway_door_path.csv \
  > results/model_random/collaborators/juliette/doorway_path.csv
```

#### Combined analysis

```sh
python -m experiments.model_random.stage_combined
```

The combined analysis uses existing evaluation data and does not
require new simulations.

---

### 7. Files and results

| File or directory | Purpose |
|---|---|
| [evaluate.py](experiments/model_random/evaluate.py) | Directional noise, replacement and clock-based fault onset |
| [compare_analysis.py](experiments/model_random/compare_analysis.py) | Model-random statistical comparisons |
| [stage_noise.py](experiments/model_random/stage_noise.py) | Milestone-triggered noise and temporal persistence |
| [stage_analysis.py](experiments/model_random/stage_analysis.py) | Stage-specific recovery and eligibility analysis |
| [stage_combined.py](experiments/model_random/stage_combined.py) | Pilot/full replication and doorway comparison |
| [results/model_random/](results/model_random/) | Summary tables, figures and reports |
| `position_study/model_random/` | Episode-level evaluation data and local cache |

The experiment scripts record checkpoint digests, initial-state
fingerprints, fault onset schedules and affected robot identities.
Complete cached evaluation batches can be reused.

The episode-level cache is ignored by Git by default.

---

### 8. Conclusions and limitations

The experimental contribution is a controlled evaluation framework
for directional action uncertainty in cooperative multi-agent
reinforcement learning.

Our main observations are:

1. Bounded directional perturbation produces less capped delivery
   delay than complete random-force replacement in the six reported
   early ±90° comparisons.

2. Recovery behavior depends on the physical state of the task,
   motivating milestone-triggered experiments instead of relying
   exclusively on predetermined action indices.

3. Large persistence effects observed in a small pilot do not
   consistently replicate on the larger evaluation bank.

4. Doorway geometry provides a complementary motivation for studying
   the interaction between spatial constraints and directional
   control uncertainty.

The conclusions remain subject to the following limitations:

- The evaluated policies are fixed checkpoints. Layout-seed
  intervals do not measure uncertainty across training seeds.
- The evaluation cases reuse matched initial scenes and are
  not independent observations.
- Later physical milestones select a subset of initial scenes.
- Pilot and full evaluation banks are analyzed separately.
- The current results do not establish a statistically significant
  persistence effect or a joint doorway-noise effect.
- The experiments are conducted in simulation and do not establish
  robustness on physical robots.

---

### References

1. Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A.,
   and Wu, Y. (2022).
   [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955).
   Advances in Neural Information Processing Systems.

2. Tessler, C., Efroni, Y., and Mannor, S. (2019).
   [Action Robust Reinforcement Learning and Applications in Continuous Control](https://proceedings.mlr.press/v97/tessler19a.html).
   Proceedings of the 36th International Conference on Machine Learning,
   PMLR 97, 6215–6224.

3. Bettini, M., Kortvelesy, R., Blumenkamp, J., and Prorok, A. (2022).
   [VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning](https://arxiv.org/abs/2207.03530).

4. Michielsen, J.
   [Doorway experiment](https://github.com/juliettemichielsen/Reinforcement-Learning-Project/tree/40e2dc8211a293b49ef1a331a431d24690236060).
   Reinforcement Learning Project, Columbia University, New York, New York.
