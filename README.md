# Robots That Cover for Broken Teammates

**ELEN E6885 Reinforcement Learning: Final Project**
A team of robots pushes a crate to a goal together. Sometimes a robot breaks: it freezes, wanders, pushes the wrong way or loses power. Can the healthy robots learn to cover for it?

---

## 1. How it works

**The simulator.** VMAS and its "Transport" task: round robots push a crate into a green goal circle.

**What a robot sees (11 numbers):** its own position and velocity, where the crate is relative to itself and to the goal, the crate's velocity, and whether the crate is on the goal. It doesn't see walls or teammates. In the doorway and corner, robots can also get the door or corner position (2 extra numbers, `--obs_door` / `--obs_corner`).

**What a robot does:** outputs a push (a force in x and y).

**Rewards:** points when the crate gets closer to the goal, negative points when it moves away, plus a small bonus for getting into position behind the crate.

**Learning: MAPPO** all robots share 1 network and each acts only on its own observations. After each round, actions that went better than expected become more likely.

**Broken robots:** are left out of the learning, since their actions weren't really chosen by the network.

---

## 2. 3 environments

| Environment | What the team must do | File | Time limit |
|---|---|---|---|
| **Open floor** | push the crate to the goal, no walls | `transport/faulty_transport.py` | 300 steps |
| **Doorway** | push the crate through a door in a wall to a goal on the other side | `transport/doorway.py` | 300 steps |
| **Corner** | push the crate along an L-shaped corridor and around a 90° turn | `transport/corner.py` | 500 steps (turning takes longer) |

(Walls are rows of fixed round posts because in VMAS 1.5 a solid box wall let the crate slip through)

**Doorway settings:** door width (`door_width`, default 0.6; the crate is 0.3 wide), door height (`door_y`), layout (`mirror`).
**Corner settings:** first-leg width (`width`, default 0.7), second-leg width (`exit_width`, the room to turn into), crate length (`crate_length`; a long crate has to rotate in the turn), layout (`mirror`).

**Mirrors (both doorway and corner environments):** 0 = original, 1 = top/bottom flip, 2 = left/right flip, 3 = both; −1 = random each episode (used for training). In the corner, 0 and 3 are left turns, 1 and 2 right turns.

**Scenario IDs** rebuild a mission exactly: in `door_w0.60_y0.30_m2_s3`, `w` = door width, `y` = door height, `m` = layout, `s` = seed. In `corner_w0.70_e0.45_l0.50_m1_s3`, `w` = width, `e` = exit width, `l` = crate length, `m` = layout, `s` = seed.

![Doorway layouts](results/scenarios/doorway_layouts.png)

![Corner layouts](results/scenarios/corner_layouts.png)

---

## 3. Faults

**Fault types**

| Type | What the broken robot does |
|---|---|
| `frozen` | stops pushing |
| `random` | pushes in random directions |
| `adversarial` | drives to the far side of the crate and pushes it the wrong way |
| `partial` | works at half power |


**A fault = `type|robot|start|duration`**, e.g. `frozen|closest|door_entry|perm`
- **type:** one of the 4 above
- **robot (which one fails):** `closest` (the healthy robot nearest the crate when the fault starts), `farthest` (a bystander, as a control), or a robot number (since robots start at random positions, this is effectively a random robot). The dataset uses `closest` (the worst case: a pusher fails) and `farthest` (a control: a robot that probably wasn't helping much).
- **duration:** `perm` (until the end) or a number of steps
- **start:** when it breaks

| Value | The fault starts when... | Environments |
|---|---|---|
| `step:N` | step N is reached (`step:0` = broken from the very start) | all |
| `contact` | a robot first touches the crate | all |
| `progress:F` | the crate has covered fraction F of its route (e.g. `progress:0.5` = halfway) | all |
| `door_near` | the crate is 0.2 before the wall | doorway |
| `door_entry` | the crate's front edge reaches the wall | doorway |
| `door_straddle` | the crate is halfway through the door | doorway |
| `turn_entry` | the crate's front edge reaches the turn | corner |
| `turn_start` | the crate is in the turn | corner |
| `turn_mid` | the crate is halfway round the turn | corner |


A mission is `healthy` or has up to 2 faults.

---

## 4. Noise
(Gaussian, mean zero, new every step and for every robot)
- **Action noise** (`action=0.10`): each push gets a random error with standard deviation 10% of the maximum force (then clipped to the maximum).
- **State noise** (`state=0.02`): every number a robot observes gets a random error with standard deviation 0.02 (the crate is 0.3 wide). The real positions stay exact; only what the robot sees is off.

Noise has its own random generator, so turning it on never changes the starting positions.

---
## 5. The scenario dataset

`results/database/manifest.csv`: **9,504 fixed missions**, so everyone tests on exactly the same ones. Each row = one mission:

| Column | Example |
|---|---|
| `env` | `open` / `doorway` / `corner` |
| `geometry` | `width=0.70;exit_width=0.45;crate_length=0.50;mirror=1` |
| `robots` | `4` / `8` |
| `faults` | `healthy`, or e.g. `frozen\|closest\|turn_entry\|perm` |
| `noise` | `action=0.10;state=0.02` or 0 (see section 4) |
| `seed` | fixes the starting positions |
| `split` | `train` / `dev` / `test` / `heldout` |

**Splits:** **train** (seeds 0–2) for training, **dev** (seed 3) for trying things out, **test** (seeds 4–5) for the final numbers (don't tune on these). **heldout** = 3 combinations never seen in training, to test whether a team can combine skills it practised separately.

**Test a team:**
```sh
python -m experiments.database.run --who db_doorway_r4 --split test --env doorway --robots 4
```
Results go to `results/database/<team>/summary.csv`: delivery rate per mission, plus `fault_cost` (how much worse than the same mission without the fault).

---

## 6. Train MAPPO on the dataset (simple model)

`experiments/database/train.py` trains plain MAPPO on the train missions. One model per environment (open, doorway, corner) and team size (4 vs 8), each starting from `runs/baseline`. Every round uses a different random train mission.

```sh
python -m experiments.database.train --env open    --robots 4 --run_name db_open_r4
python -m experiments.database.train --env doorway --robots 4 --run_name db_doorway_r4
python -m experiments.database.train --env corner  --robots 4 --run_name db_corner_r4
python -m experiments.database.train --env open    --robots 8 --run_name db_open_r8
python -m experiments.database.train --env doorway --robots 8 --run_name db_doorway_r8
python -m experiments.database.train --env corner  --robots 8 --run_name db_corner_r8
```
Saves to `runs/<run_name>/`.

---


## 7. Task Difficulty, Actuator Faults and Mass-Randomized MAPPO

**Research question:** Can a cooperative multi-agent policy maintain effective
transportation under increasing physical difficulty and actuator failures?
Does training across multiple crate masses improve robustness compared
with fixed-mass training?

This study extends the common scenario database through three stages:
fixed-checkpoint evaluation, controlled MAPPO training, and matched
post-training evaluation.

### 7.1. Original Experiment — Physical Difficulty and Unseen Actuator Faults

We evaluate the original MAPPO baseline and the earlier fault-trained teacher
at crate masses 10, 15, 20, 25 and 30.

| Established fault | Affected robots | Duration |
|---|---:|---:|
| Healthy | 0 | 0 |
| Single-75 | 1 | 75 actions |
| Single-150 | 1 | 150 actions |
| Double-75 | 2 | 75 actions |

We additionally investigate partial actuator degradation through

$$
\widetilde{a}_t^i=\alpha a_t^i,
\qquad
\alpha\in\{1,0.75,0.50,0.25\}.
$$

The original policies are evaluated without retraining. Actuator degradation
is applied for the first 150 actions.

Across the established-fault and unseen-actuator experiments, the 40K
and 1M evaluation banks comprise **2,080,000 rollouts**, including repeated
healthy controls and excluding pilots.

Increasing mass from 10 to 30 reduces healthy delivery within 300 actions
from 67.85% to 21.74% for the baseline and from 69.76% to 22.69% for the
earlier teacher.

![Original mass sweep](results/task_difficulty/mass_1000000_episodes/mass_curves.png)

[Established versus unseen actuator faults](results/task_difficulty/comparison_1000000_episodes/COMPARISON.md) |
[Large-scale replication](results/task_difficulty/replication_40k_vs_1m.csv)

### 7.2. Extension — Database-Based Mass-Randomized Training

The original experiment motivates a controlled intervention: exposing the
policy to multiple physical dynamics during training.

We restrict the shared scenario database to the open-floor, four-robot
environment, containing 72 training, 24 development and 48 test missions.

| Policy | Training mass | Training seeds |
|---|---|---:|
| Original baseline | Existing checkpoint | Reference |
| Fixed-mass MAPPO | 10 | 5 |
| Variable-mass MAPPO | 10, 15, 20, 25, 30 | 5 |

Both training arms initialize from the same baseline actor. Within each seed
pair, the architecture, optimizer settings, reward structure, sampled missions,
simulator seeds and training budgets are matched.

Each trained policy receives:

- 200 training rounds
- 33 parallel environments
- 300 actions per environment per round
- 1,980,000 environment frames

The ten trained policies therefore receive **19.8 million additional
environment frames**.

#### Mathematical Foundation

Under centralized training and decentralized execution (CTDE), each robot
samples an action from the shared actor using its local observation:

$$
a_t^i\sim\pi_\theta(\cdot\mid o_t^i).
$$

Let $P_m$ denote the environment transition kernel associated with crate
mass $m$. Variable-mass training approximates the objective

$$
J_{\mathrm{var}}(\theta)
=
\frac{1}{5}
\sum_{m\in\{10,15,20,25,30\}}
\mathbb{E}_{\tau\sim(\pi_\theta,P_m)}
\left[
\sum_{t=0}^{T-1}\gamma^t r_t
\right].
$$

Fixed-mass training instead optimizes the return under $P_{10}$.

Both arms use the MAPPO clipped policy objective:

$$
L^{\mathrm{clip}}(\theta)
=
\mathbb E_{t,i}
\left[
\min\left(
\rho_t^i\widehat A_t^i,
\operatorname{clip}(\rho_t^i,1-\epsilon,1+\epsilon)
\widehat A_t^i
\right)
\right],
$$

where

$$
\rho_t^i
=
\frac{\pi_\theta(a_t^i\mid o_t^i)}
{\pi_{\theta_{\mathrm{old}}}(a_t^i\mid o_t^i)}.
$$

Advantages are computed using generalized advantage estimation (GAE),
normalized over healthy robots and set to zero for faulty robots.

Variable-mass training is therefore a form of dynamics randomization
within MAPPO, rather than a separate reinforcement learning algorithm.

### 7.3. Post-Training Evaluation

| Evaluation protocol | Total rollouts |
|---|---:|
| Common database benchmark | 132,000 |
| Original matched fault replay | 440,000 |
| Deduplicated replay records | 385,000 |

The replay compares eleven policy checkpoints across five masses, five
layout seeds and 200 scenes per layout seed.

The established opposing-drive and partial-actuator protocols are
reproduced under identical initial states and affected robot identities.

The evaluation deadline is 300 actions, with a maximum horizon of 900.

Matched fault delay is defined as

$$
\Delta T
=
\min(T_{\mathrm{fault}},900)
-
\min(T_{\mathrm{healthy}},900).
$$

Positive fault delay indicates additional time attributable to the
faulted rollout relative to its matched healthy control.

The new database-trained models encounter half-power actuator faults
during training. Their actuator evaluation consequently measures
generalization to different fault severities and temporal schedules,
rather than an entirely unseen fault family.

### 7.4. Experimental Results

Delivery within 300 actions, averaged across the six faulty conditions
in the matched replay:

| Mass | Baseline | Fixed-mass MAPPO | Variable-mass MAPPO |
|---:|---:|---:|---:|
| 10 | 54.23% | 54.71% | 52.03% |
| 15 | 38.08% | 39.02% | 36.87% |
| 20 | 26.87% | 27.89% | 26.53% |
| 25 | 20.33% | 21.62% | 20.58% |
| 30 | 16.20% | 17.09% | 16.32% |

#### Finding 1 — Physical Difficulty Persists after Training

Increasing mass reduces delivery performance in all three policy groups.

Variable-mass training does not improve timely delivery relative to
fixed-mass training under the tested protocol.

The paired differences in delivery success (variable minus fixed,
percentage points) are:

| Mass | Mean difference | Paired 95% confidence interval |
|---:|---:|---:|
| 10 | -2.67 | [-4.15, -1.19] |
| 15 | -2.15 | [-3.26, -1.03] |
| 20 | -1.36 | [-2.27, -0.45] |
| 25 | -1.04 | [-1.87, -0.22] |
| 30 | -0.77 | [-1.73, 0.19] |

Confidence intervals use the five independent training-seed pairs.

![Paired training benefit](results/task_difficulty/database_mass/replay_n200/paired_benefit.png)

#### Finding 2 — Fault Delay and Absolute Performance Are Distinct

Under severe actuator degradation at mass 30, variable-mass training
reduces mean matched fault delay from 26.34 to 25.74 actions relative
to fixed-mass training.

However, delivery within 300 actions decreases from 18.92% to 18.12%.
The pooled fault-delay confidence intervals contain zero across all
five masses.

A smaller incremental fault delay therefore does not necessarily
indicate a more capable or robust transportation policy.

![Established fault comparison](results/task_difficulty/database_mass/replay_n200/verified_curves.png)

![Actuator degradation comparison](results/task_difficulty/database_mass/replay_n200/actuator_curves.png)

#### Finding 3 — Spatial Difficulty and the Delivery Deadline

At mass 30, all three policy groups achieve 0% delivery within 300
actions on far layouts, averaged across the six faulty conditions.

By 900 actions, delivery reaches 72.20%, 71.20% and 66.22% for the
baseline, fixed-mass and variable-mass policies, respectively.

This illustrates the importance of separating timely delivery
from eventual task completion.

![Spatial difficulty comparison](results/task_difficulty/database_mass/replay_n200/distance_curves.png)

[Database benchmark results](results/task_difficulty/database_mass/test/) |
[Matched replay results](results/task_difficulty/database_mass/replay_n200/) |
[Paired statistical contrasts](results/task_difficulty/database_mass/replay_n200/contrasts.csv)

### 7.5. Visual Demonstration — Matched Policy Comparison

The following synchronized animations compare the original baseline, fixed-mass MAPPO and variable-mass MAPPO at crate masses 10 and 30.

Each six-panel comparison shares identical initial configurations and affected robot identities. Scenes are selected by median initial distance within the near-distance group, retaining only configurations where all six matched healthy controls deliver within 900 actions. Faulted outcomes are not used for scene selection.

These animations provide conditional qualitative illustrations, rather than representative estimates of population performance.

#### Verified Fault — Opposing Drive

One robot uses an opposing drive during the first 150 actions.

Layout **931501**, training seed **201**, scene **170**, affected robot **4**.

![Verified Fault — Opposing Drive](results/task_difficulty/database_mass/replay_n200/visuals/single_150_m10_m30_near_s201_l931501_scene170.gif)

[Episode metadata and delivery times](results/task_difficulty/database_mass/replay_n200/visuals/single_150_m10_m30_near_s201_l931501_scene170.csv)

#### Actuator Degradation — 25% Effectiveness

One robot executes 25% of its commanded action during the first 150 actions.

Layout **931501**, training seed **201**, scene **170**, affected robot **4**.

![Actuator Degradation — 25% Effectiveness](results/task_difficulty/database_mass/replay_n200/visuals/gain_0p25_m10_m30_near_s201_l931501_scene170.gif)

[Episode metadata and delivery times](results/task_difficulty/database_mass/replay_n200/visuals/gain_0p25_m10_m30_near_s201_l931501_scene170.csv)

#### Interpretation

- Blue: operating robot.
- Red: active actuator fault.
- Orange ring: affected robot.
- Brown: crate and transportation trajectory.
- Green: destination.
- Short trajectory trails: recent robot movement.

The camera uses a common spatial scale across all six panels. Robot markers are enlarged for visibility while their recorded centers and crate geometry remain unchanged.

Each trajectory freezes at first delivery. The delivery deadline is 300 actions, with an evaluation cap of 900 actions.

The numerical annotations summarize the full matched replay evaluation, rather than the individual displayed episode.

[Original unconditioned failure example](results/task_difficulty/database_mass/replay_n200/visuals/single_150_m10_m30_near_s201_l931501_scene122.gif): all six healthy and faulted trajectories failed to deliver within 900 actions.

[Visualization implementation](experiments/task_difficulty/trained_visualization.py)

### 7.6. Conclusion and Future Directions

Across the tested training budget and mass distribution, mass
randomization alone does not establish improved fault tolerance.

The experiments identify the importance of physical difficulty,
initial spatial configuration, fault mechanism and recovery horizon
in evaluating cooperative multi-agent policies.

Future extensions include:

- Curriculum learning over increasing physical difficulty.
- Teacher-guided recovery across multiple physical dynamics.
- Generalization to genuinely unseen masses and actuator fault families.
- Extension to doorway and corner environments.

### References

1. Yu et al. (2022).
   [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955).
   NeurIPS.

2. Schulman et al. (2017).
   [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).

3. Schulman et al. (2016).
   [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
   ICLR.

4. Bettini et al. (2022).
   [VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning](https://arxiv.org/abs/2207.03530).
   DARS.

5. Peng et al. (2018).
   [Sim-to-Real Transfer of Robotic Control with Dynamics Randomization](https://arxiv.org/abs/1710.06537).
   ICRA.



