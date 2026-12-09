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

## 7. Model-random — Learning under directional actuator noise

Can cooperative robots recover when a teammate's intended force is corrupted in direction? Can exposure to such uncertainty during MAPPO training improve collective recovery?

This study builds on the team's scenario database and extends the task-difficulty experiments from actuator magnitude to directional uncertainty, fault onset and temporal persistence.

### Mathematical formulation

During a 75-action disturbance, rotate the force of one robot:

```math
\widetilde u_t^{(i)}=R(\varepsilon_t)u_t^{(i)},\qquad
R(\varepsilon)=
\begin{pmatrix}
\cos\varepsilon&-\sin\varepsilon\\
\sin\varepsilon&\cos\varepsilon
\end{pmatrix}.
```

The force magnitude is preserved:

```math
\|\widetilde u_t^{(i)}\|_2=\|u_t^{(i)}\|_2.
```

For fault onset $\tau$, angular bound $\alpha$ and hold length $B$,

```math
\xi_k\overset{\mathrm{iid}}{\sim}\mathcal U(-\alpha,\alpha),
\qquad
\varepsilon_t=\xi_{\lfloor(t-\tau)/B\rfloor}.
```

This separates independent directional jitter ($B=1$) from temporally correlated misalignment ($B=15,75$).

### From evaluation to reinforcement learning

| Experiment | Scale | Main finding |
|---|---:|---|
| Directional noise | 544 + 102,000 rollouts | Directional rotation causes less average capped delay than random-force replacement under early ±90° faults. |
| Stage noise | 1,000 + 30,000 rollouts | Recovery depends on physical-stage eligibility; no clear monotonic persistence effect was established. |
| Database-trained MAPPO | 15 new policies | Matched training comparison of control, jitter and persistent disturbance. |

[Directional-noise analysis](results/model_random/noise_102000_episodes/analysis/COMPARISON.md) |
[Stage-noise and doorway comparison](results/model_random/stage_noise/combined_1000_30000/COMBINED_ANALYSIS.md)


#### Directional uncertainty and fault timing

![Directional sensitivity](results/model_random/noise_102000_episodes/analysis/direction_sensitivity.png)

![Fault timing](results/model_random/noise_102000_episodes/analysis/fault_timing.png)

#### Physical-stage sensitivity and temporal persistence

![Persistence replication](results/model_random/stage_noise/combined_1000_30000/persistence_replication.png)

[Milestone eligibility](results/model_random/stage_noise/combined_1000_30000/eligibility_replication.png)

#### Connection to doorway difficulty

![Doorway comparison](results/model_random/stage_noise/combined_1000_30000/juliette_doorway_reference.png)

The doorway results motivate investigating directional
uncertainty under geometric constraints. Joint doorway-noise
training remains future work.


### Database-trained MAPPO

Unlike the earlier fixed-checkpoint evaluations, we train new policies from scratch using the four-robot open-floor scenario database.

| Training arm | Added angular disturbance |
|---|---|
| Control | None |
| Jitter | Independent rotation, hold 1 |
| Persistent | Correlated rotation, hold 15 |

All three arms use five matched training seeds (201–205), 1.98 million environment frames per policy and 29.7 million frames in total.

The shared actor and centralized critic optimize the MAPPO clipped objective:

```math
L^{\mathrm{CLIP}}(\theta)=
\mathbb E_{t,i}\left[
\min\left(
\rho_t^{(i)}\widehat A_t^{(i)},
\operatorname{clip}(\rho_t^{(i)},1-\epsilon,1+\epsilon)
\widehat A_t^{(i)}
\right)\right].
```

![MAPPO learning curves](results/model_random/training/analysis/learning_curves.png)

### Held-out benchmark

75,000 angular evaluation rollouts test four physical stages, two angular bounds and three hold lengths, including unseen hold length 75.

![Nominal versus perturbed performance](results/model_random/training/analysis/nominal_vs_perturbed.png)

| Policy | Nominal success | Perturbed success |
|---|---:|---:|
| Legacy baseline | 70.50% | 69.72% |
| Control | 14.60% | 14.75% |
| Jitter-trained | 14.80% | 14.44% |
| Persistent-trained | 15.60% | 14.19% |

Perturbed success averages approach, contact and 50% progress conditions, including milestone-ineligible cases.

Across five paired training seeds, the jitter and persistent arms differ from the control by −0.31 and −0.56 percentage points, respectively. Both approximate 95% confidence intervals include zero.

Neither treatment establishes improved robustness under the current training budget. Low nominal performance and limited late-stage fault exposure constrain the interpretation.

[Benchmark data](results/model_random/training/analysis/angular_benchmark.csv) |
[Matched-seed analysis](results/model_random/training/analysis/angular_paired_primary.csv) |
[Stage eligibility](results/model_random/training/analysis/stage_exposure.png)


![Stage-dependent fault exposure](results/model_random/training/analysis/stage_exposure.png)

[Unseen persistent angular disturbance](results/model_random/training/analysis/unseen_persistence.png)


### Recovery demonstrations

Blue = healthy robots; orange = angularly disturbed robot; red = crate; green = goal or delivered crate.

The dashed arrow represents the force before rotation, while the orange arrow represents its executed direction. Robot markers are enlarged for visualization only.

![Persistent angular-noise recovery](results/model_random/training/visualizations/persistent_scene13.gif)

Matched contact faults: ±90° angular bound, 75-action hold, layout seed 4.

| Scene | Baseline | Control | Jitter | Persistent |
|---|---:|---:|---:|---:|
| 13 | 183 | Timeout | Timeout | 246 |
| 25 | 103 | 138 | 128 | Timeout |

Values are delivery actions; timeout = 300 actions.

[Four-policy comparison: scene 13](results/model_random/training/visualizations/contact_angle90_hold75_s201_l4_scene13.gif) |
[Four-policy comparison: scene 25](results/model_random/training/visualizations/contact_angle90_hold75_s201_l4_scene25.gif)

These demonstrations illustrate contrasting recovery trajectories rather than statistical superiority.

### Future work

Juliette's doorway and corner experiments motivate investigating angular precision during spatially constrained transportation. A natural next step is matched-budget fine-tuning from a competent common checkpoint, followed by doorway and corner angular-noise training and evaluation.

### Implementation and references

[Training and evaluation](experiments/model_random/database_noise.py) |
[Analysis](experiments/model_random/training_report.py) |
[Visualization](experiments/model_random/trained_visualization.py)

- Yu et al. (2022). [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955). NeurIPS.
- Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Schulman et al. (2016). [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438). ICLR.
- Tessler et al. (2019). [Action Robust Reinforcement Learning and Applications in Continuous Control](https://proceedings.mlr.press/v97/tessler19a.html). ICML.
- Bettini et al. (2022). [VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning](https://arxiv.org/abs/2207.03530).
