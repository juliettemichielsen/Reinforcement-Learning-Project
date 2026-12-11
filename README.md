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

### Dec 9 — original database training note (Juliette)

I trained all 6 and saved in `runs/db_<env>_r<robots>/`. Training looked stable for open (4 and 8 robots) and doorway (4 robots). **`db_doorway_r8` got worse during training** (0.61 → 0.31), so plain MAPPO looks unstable there.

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
| Geometry-aware fine-tuning | 45 fine-tuned policies + 105,600 evaluations | State and geometry modulate the effect of temporal persistence; no consistent training advantage. |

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

The doorway results motivated investigating directional uncertainty under geometric constraints. The completed geometry-aware fine-tuning study is presented in Section 8.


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

### Extension to geometry-aware fine-tuning

The scratch-trained benchmark motivates initializing from the environment-specific database checkpoints and comparing matched-budget fine-tuning, rather than training from scratch. Section 8 reports this completed extension.

### Implementation and references

[Training and evaluation](experiments/model_random/database_noise.py) |
[Analysis](experiments/model_random/training_report.py) |
[Visualization](experiments/model_random/trained_visualization.py)

- Yu et al. (2022). [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955). NeurIPS.
- Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Schulman et al. (2016). [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438). ICLR.
- Tessler et al. (2019). [Action Robust Reinforcement Learning and Applications in Continuous Control](https://proceedings.mlr.press/v97/tessler19a.html). ICML.
- Bettini et al. (2022). [VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning](https://arxiv.org/abs/2207.03530).
---

## 8. Geometry-aware MAPPO — state-dependent and temporally correlated actuator noise

**Research question.** Does the effect of angular actuator noise depend on the task geometry, the physical state at fault onset, and the persistence of the disturbance? Does noise-aware fine-tuning improve recovery relative to matched no-added-angular-noise training?

This extension uses Juliette's [scenario database](results/database/manifest.csv) and three four-robot checkpoint families from `main` (database training commit `b3f9a12`). It retains the open-floor, doorway and corner geometries and their native fault/noise settings, adding the magnitude-preserving rotation defined in Section 7.

### 8.1 Matched training and held-out protocol

- Initialize each training arm from the same environment-specific reference actor (`db_open_r4`, `db_doorway_r4` or `db_corner_r4`); train with a newly initialized centralized critic and matched MAPPO settings.
- Three training arms: control (no additional angular noise), jitter (hold 1), persistent (hold 15). The two noise arms inject a 75-action disturbance with probability 0.75, using a uniformly selected robot and angular bound 45° or 90° with equal probability.
- Train each arm at five matched seeds (201–205), with 100 training rounds and a requested 10,000 frames per round. The full study comprises **45 fine-tuned policies**, plus three inherited reference policies.
- Test ±90° at each physical milestone using holds 1, 15 and 75, alongside a nominal angular control. Hold 75 is unseen during fine-tuning.
- Evaluate five scenes per held-out healthy-native mission row; retain both native Gaussian-noise backgrounds. The control arm is not necessarily free of native faults/noise during training.

| Environment | Held-out mission rows | Physical fault onset | Delivery deadline | Evaluation rollouts |
|---|---:|---|---:|---:|
| Open floor | 4 | Contact, 50% progress, 80% progress | 300 | 3,200 |
| Doorway | 48 | Contact, door entry, door straddle | 300 | 38,400 |
| Corner | 80 | Contact, turn entry, turn midpoint | 500 | 64,000 |
| **Total** | **132** | | | **105,600** |

The count is 16 policies per environment × 10 angular conditions × 5 scenes per row × 132 held-out rows, summed over environments. The 105,600 rollouts are matched evaluations, not independent training replicates.

### 8.2 Nominal delivery performance

| Geometry | Reference | Control | Jitter-trained | Persistent-trained |
|---|---:|---:|---:|---:|
| Open floor | 75.00% | 72.00% | 69.00% | 68.00% |
| Doorway | 25.00% | 28.67% | 28.08% | 27.58% |
| Corner | 44.00% | 39.85% | 43.70% | 41.85% |

![Nominal delivery across geometries](results/model_random/geometry_noise/analysis/nominal_success.png)

Fine-tuning improves the doorway point estimates relative to the inherited reference, while the corner jitter arm has a descriptive gain of 3.85 percentage points over its matched control. Its paired 95% interval is [−4.00, 11.70] pp. None of the nominal noise-arm versus control contrasts establishes a reliable advantage. Reference values represent single checkpoints, not five-seed estimates.

### 8.3 Geometry × physical stage × persistence

For geometry $g$, milestone $s$, training arm $p$ and angle hold $h$, define the delivery loss $L$ and capped-time persistence contrast $\Delta T$:

```math
L_{g,s,h}^{(p)}=100\left(S_{g,0}^{(p)}-S_{g,s,h}^{(p)}\right),
\qquad
\Delta T_{g,s}^{(p)}=T_{g,s,75}^{(p)}-T_{g,s,1}^{(p)}.
```

Here $S$ is delivery probability by the native deadline; $T$ is mean capped delivery time, with unsuccessful runs assigned the deadline. Positive $\Delta T$ means hold 75 is more impairing than hold 1.

| Geometry / milestone | Control $\Delta T$ (actions) | Paired 95% interval |
|---|---:|---:|
| Open floor / contact | −5.60 | [−7.78, −3.42] |
| Open floor / 50% progress | +3.25 | [2.31, 4.19] |
| Doorway / contact | −4.60 | [−8.41, −0.78] |
| Corner / contact | +5.00 | [0.91, 9.08] |
| Corner / mid-turn | −1.91 | [−2.67, −1.14] |

![Geometry, state and persistence: normalized capped delivery delay](results/model_random/geometry_noise/analysis/capped_delay.png)

**Main finding:** persistence is not uniformly harmful. At open-floor contact, hold 75 produces less capped delay than hold 1; at 50% progress, the direction of that contrast reverses. The within-open-floor difference of the two persistence contrasts is +8.85 actions (control), +9.85 (jitter) and +8.02 (persistent), with exploratory paired 95% intervals [6.59, 11.11], [5.31, 14.39] and [5.18, 10.86], respectively. Contact-stage contrasts also differ in sign between open floor/doorway and corner. Cross-geometry comparisons are descriptive because the mission banks, deadlines and initializers differ.

Noise-aware fine-tuning does **not** establish consistent robustness improvements. All informative hold-75 delivery-loss reductions versus matched control have intervals including zero. An exploratory open-floor 50%-progress training-regime × persistence interaction is −7.0 pp [−10.40, −3.60] (persistent versus jitter); this is a local finding, not a general advantage.

### 8.4 Exposure and interpretation

![Delivery loss by geometry and milestone](results/model_random/geometry_noise/analysis/fault_cost.png)

![Actual angular-fault exposure](results/model_random/geometry_noise/analysis/fault_exposure.png)

Contact faults are nearly universally applied, while many later milestones are not reached before the deadline or delivery. In particular, open-floor 80% progress has **zero actual fault exposure**; its zero penalty must not be interpreted as fault tolerance. All benchmark scenes remain in the unconditional estimates. Report exposure separately, and interpret low-exposure stages cautiously.

Confidence intervals are exploratory paired t intervals over five training seeds (not over all episodes); they are not adjusted for multiple comparisons. Initializers and mission banks are environment-specific, so this is not a zero-shot transfer or a pure causal comparison of geometry alone.

### 8.5 Matched recovery demonstrations

All replays use Juliette's held-out mission geometry, actual simulator trajectories, the same initial scene and affected robot across panels, a clean Gaussian background, and the original evaluation batch size. The generator checks replay delivery, onset and effective exposure against the stored episode records. Scene selection uses common exposure, **not delivery outcome**. Robots are enlarged for display only; the simulator and force magnitudes are unchanged.

**Open floor — contact, hold 1 versus 75.** All four comparison panels deliver at action 41; the fault ends early because delivery terminates the episode.

![Open-floor contact persistence replay](results/model_random/geometry_noise/visualizations/final/open_contact_persistence.gif)

**Doorway — entry, hold 1 versus 75.** All four panels miss the 300-action deadline in this narrow-door scene, illustrating the difficulty of completing delivery even when a crossing may occur.

![Doorway entry persistence replay](results/model_random/geometry_noise/visualizations/final/doorway_milestone_persistence.gif)

**Corner — contact, four training regimes.** Reference and persistent-trained policies deliver at actions 238 and 223; control and jitter-trained policies miss the 500-action deadline. This selected scene illustrates contrasting behavior, not statistically significant training superiority.

![Corner contact training comparison](results/model_random/geometry_noise/visualizations/final/corner_contact_training.gif)

#### Complete replay gallery (12 GIFs)

| Geometry | Contact: training | Contact: persistence | Milestone: training | Milestone: persistence |
|---|---|---|---|---|
| Open floor (50% progress) | [Watch](results/model_random/geometry_noise/visualizations/final/open_contact_training.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/open_contact_persistence.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/open_milestone_training.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/open_milestone_persistence.gif) |
| Doorway (entry) | [Watch](results/model_random/geometry_noise/visualizations/final/doorway_contact_training.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/doorway_contact_persistence.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/doorway_milestone_training.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/doorway_milestone_persistence.gif) |
| Corner (mid-turn) | [Watch](results/model_random/geometry_noise/visualizations/final/corner_contact_training.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/corner_contact_persistence.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/corner_milestone_training.gif) | [Watch](results/model_random/geometry_noise/visualizations/final/corner_milestone_persistence.gif) |

[Contact replay records](results/model_random/geometry_noise/visualizations/final/contact_replay_cases.csv) |
[Milestone replay records](results/model_random/geometry_noise/visualizations/final/milestone_replay_cases.csv)

### 8.6 Results and reproducibility

[Experiment protocol](experiments/model_random/GEOMETRY_NOISE.md) |
[Full evaluation results](results/model_random/geometry_noise/analysis/RESULTS.md) |
[Training-seed metrics](results/model_random/geometry_noise/analysis/seed_metrics.csv) |
[Geometry metrics](results/model_random/geometry_noise/analysis/geometry_metrics.csv) |
[Training contrasts](results/model_random/geometry_noise/analysis/training_contrasts.csv) |
[Persistence contrasts](results/model_random/geometry_noise/analysis/persistence_contrasts.csv) |
[Training–persistence interaction](results/model_random/geometry_noise/analysis/interaction.csv)

From the repository root after the evaluation has completed:

```sh
python -m experiments.model_random.geometry_analysis
python -m experiments.model_random.geometry_final_gifs
python -m experiments.model_random.geometry_final_gifs --contact
```

[Training and evaluation](experiments/model_random/geometry_noise.py) |
[Offline analysis](experiments/model_random/geometry_analysis.py) |
[Parallel evaluation resume](experiments/model_random/geometry_parallel_resume.py) |
[Matched GIF generation](experiments/model_random/geometry_final_gifs.py)

**Conclusion.** Directional fault tolerance depends on when and where the disturbance occurs, not just its angular bound. The geometry-aware benchmark provides evidence of stage-dependent persistence effects while showing that angular-noise training alone is insufficient to establish a consistent robustness advantage under this protocol. Controlled versus randomized clock-onset training, exposure-matched later-stage studies and cross-environment transfer remain future work.

---

## References

### Reinforcement learning and multi-agent learning

1. Schulman, J., et al. (2017).
   [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
   arXiv:1707.06347.

2. Schulman, J., et al. (2016).
   [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
   International Conference on Learning Representations (ICLR).

3. Yu, C., et al. (2022).
   [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955).
   Advances in Neural Information Processing Systems (NeurIPS), 35.

### Robust reinforcement learning and stochastic actuator disturbances

4. Tessler, C., Efroni, Y., & Mannor, S. (2019).
   [Action Robust Reinforcement Learning and Applications in Continuous Control](https://proceedings.mlr.press/v97/tessler19a.html).
   International Conference on Machine Learning (ICML), 6215–6224.

5. Peng, X. B., Andrychowicz, M., Zaremba, W., & Abbeel, P. (2018).
   [Sim-to-Real Transfer of Robotic Control with Dynamics Randomization](https://arxiv.org/abs/1710.06537).
   IEEE International Conference on Robotics and Automation (ICRA).

6. Hollenstein, J., Martius, G., & Piater, J. (2024).
   [Colored Noise in PPO: Improved Exploration and Performance through Correlated Action Sampling](https://arxiv.org/abs/2312.11091).
   AAAI Conference on Artificial Intelligence, 38, 12466–12472.

### Simulation and statistical evaluation

7. Bettini, M., et al. (2022).
   [VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning](https://arxiv.org/abs/2207.03530).
   arXiv:2207.03530.

8. Agarwal, R., et al. (2021).
   [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html).
   Advances in Neural Information Processing Systems (NeurIPS), 34.