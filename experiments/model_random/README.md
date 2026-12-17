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

**Scenario IDs** rebuild a mission exactly: in `door_w0.60_y0.30_m2_s3`, `w` = door width, `y` = door height, `m` = layout, `s` = seed. In `corner_w0.70_e0.70_l0.50_m1_s3`, `w` = width, `e` = exit width, `l` = crate length, `m` = layout, `s` = seed.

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

`results/database/manifest.csv`: **8,352 fixed missions**, so everyone tests on exactly the same ones. Each row = one mission:

| Column | Example |
|---|---|
| `env` | `open` / `doorway` / `corner` |
| `geometry` | `width=0.70;exit_width=0.70;crate_length=0.50;mirror=1` |
| `robots` | `4` / `8` |
| `faults` | `healthy`, or e.g. `frozen\|closest\|turn_entry\|perm` |
| `noise` | `action=0.10;state=0.02` or 0 (see section 4) |
| `seed` | fixes the starting positions |
| `split` | `train` / `dev` / `test` / `heldout` |

**Splits:** **train** (seeds 0–2) for training, **dev** (seed 3) for trying things out, **test** (seeds 4–5) for the final numbers (don't tune on these). **heldout** = 2 combinations never seen in training (a tight doorway where the nearest pusher fails just before the door, and a temporary fault halfway round the turn), to test whether a team can combine skills it practised separately.

**Test a team:**
```sh
python -m experiments.database.run --who db_doorway_r4 --split test --env doorway --robots 4
```
Results go to `results/database/<team>/summary.csv`: delivery rate per mission, `fault_cost` (how much worse than the same mission without the fault) and `fault_cost_started` (the same, but only on episodes where the fault actually happened). `python -m experiments.database.report` puts all evaluated teams side by side.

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
Saves to `runs/<run_name>/`. Uses entropy bonus 0.003 (best in a dev sweep; 0.001 made some models collapse). Use `--seed 1`, `--seed 2`, … with different run names to train several seeds.

---

### Dec 11

The 6 models in `runs/db_*` were trained with the old entropy bonus (0.001), and the corner ones partly on a corner layout that was later removed as unsolvable. Two collapsed during training (corner 4 robots: 0.44 → 0.14, doorway 8 robots: 0.64 → 0.27). Don't use them as the final plain MAPPO results: retrain with the new default and several seeds.

---

## 7. Database-trained MAPPO — Learning under directional actuator noise

Can a four-robot team learn to recover when one robot pushes in the wrong direction? Using the corrected open-floor benchmark, we vary how long the directional error persists while keeping the force magnitude fixed. All nine policies are trained from scratch on the corrected database.

### Fault model and training

Let $u_t$ be the selected robot’s force after the database’s native action processing, $\tau$ the fault onset, and $h$ the number of actions between angle draws. During the 75-action fault window,

```math
\widetilde{u}_t =
\begin{pmatrix}
\cos\varepsilon_k & -\sin\varepsilon_k \\
\sin\varepsilon_k & \cos\varepsilon_k
\end{pmatrix}u_t,\quad
k=\left\lfloor \frac{(t-\tau)}{h} \right\rfloor,\quad
\varepsilon_k\overset{\mathrm{iid}}{\sim}\mathcal{U}(-\theta,\theta).
```

The rotation preserves the Euclidean norm of the force. Native drive faults take priority. In both noise-training arms, a burst is scheduled with probability 0.75. The affected robot and onset are sampled uniformly, with onset at action index 0–150. The angle bound θ is chosen with equal probability from 45° and 90°.

<div align="center">

| Training arm | Added directional disturbance |
| --- | --- |
| Control | None. The database’s native faults and noise still apply. |
| Jitter | Redraw the angle each action (`h = 1`). |
| Persistent | Hold each angle for 15 actions (`h = 15`). |

</div>

MAPPO uses a shared actor with local observations and a centralized critic. For each sampled action, the clipped actor objective is

```math
J_{\mathrm{clip}}(\phi)=\mathbb{E}_{t,i}\!\left[\min\!\left(\rho\widehat{A},\bar{\rho}\widehat{A}\right)\right], \quad \rho=\frac{\pi_\phi(a_t^{(i)}\mid o_t^{(i)})}{\pi_{\phi_{\mathrm{old}}}(a_t^{(i)}\mid o_t^{(i)})}, \quad \bar{\rho}=\mathrm{clip}(\rho,1-\delta,1+\delta).
```

- $t$ is the rollout step and $i$ is the robot. The expectation averages over sampled robot–step pairs.
- $o_t^{(i)}$ is robot $i$’s local observation, and $a_t^{(i)}$ is its sampled action before any actuator fault is applied.
- $\phi$ is the current actor’s parameters, and $\phi_{\mathrm{old}}$ is the actor’s parameters when the rollout was collected. $\pi_\phi(a\mid o)$ is the density of action $a$ given observation $o$.
- $\widehat A=\widehat A_t^{(i)}$ is the estimated advantage for that robot and step, computed using generalized advantage estimation (GAE) with the centralized critic’s value estimates.
- $\rho$ is the current-to-old action-density ratio. $\bar\rho$ clips it to $[1-\delta,1+\delta]=[0.8,1.2]$.

The training loss also includes the critic loss and an entropy bonus.

We trained each arm at matched seeds 0, 1, and 2. Each policy used 200 rounds (**1.98 million environment frames**) and an entropy coefficient of **0.003**.

### MAPPO learning curves

<p align="center">
  <img src="results/model_random/training/db_v2_test/analysis/learning_curves.png" alt="MAPPO learning curves for control, jitter, and persistent training" width="800">
</p>

The curves show delivery during training over 1.98 million environment frames. Each line shows the trailing 10-round mean across training seeds 0, 1, and 2. Shading shows one standard deviation across seeds.

[Training summary by arm and seed](results/model_random/training/db_v2_test/analysis/learning_summary.csv)

### Held-out results

We evaluated nine policies on four held-out missions, with 50 scenes per mission and 25 conditions per policy, for **45,000 rollouts**. Each policy faced one nominal condition and 24 angular-noise conditions. The noise conditions crossed four onset stages (approach, first crate contact, 50% progress, and 80% progress), two angle bounds (±45° and ±90°), and three angle holds (1, 15, and 75 actions). The 75-action hold was unseen during training.

<p align="center">
  <img src="results/model_random/training/db_v2_test/analysis/section7_db_v2_directional_noise.png" alt="Section 7 delivery rates and paired differences" width="800">
</p>

<div align="center">

| Training arm | Nominal delivery by action 300 | Delivery in angular-noise conditions by action 300 |
| --- | ---: | ---: |
| Control | 25.33% | 24.37% |
| Jitter | 21.33% | 20.62% |
| Persistent | 19.83% | 20.01% |

</div>

The angular-noise average covers approach, first contact, and 50% progress. It includes scenes where the scheduled fault never triggered. Fault exposure was **100%** at approach and first contact, **33–40%** at 50% progress, and **0%** at 80% progress. The 80% stage is reported in the exposure table and excluded from the angular-noise average.

Persistent training reduced the drop from nominal delivery by **1.14 percentage points** versus control (exploratory 95% interval **[0.12, 2.16]**). Its nominal delivery rate was already **5.50 points lower** than control. Under angular noise, persistent delivered **4.36 points less often** than control on average (interval **[−15.80, 7.08]**), and control delivered more often in every matched seed. Both intervals use the **three paired training seeds**.

[Full report and fault exposure](results/model_random/training/db_v2_test/analysis/RESULTS.md) · [Seed-level contrasts](results/model_random/training/db_v2_test/analysis/matched_seed_statistics.csv)

<div align="center">

| Training arm | First 10 rounds | Final 10 rounds | Final vs. previous 10 rounds |
| --- | ---: | ---: | ---: |
| Control | 1.11% | 21.25% | +0.78 pp |
| Jitter | 1.11% | 17.69% | −0.58 pp |
| Persistent | 1.31% | 16.98% | +0.27 pp |

</div>

During 1.98 million environment frames, delivery improved in all three training arms. The final 10-round average changed by less than 0.8 percentage points from the preceding 10 rounds in each arm. All rates are on-policy training delivery percentages averaged across three matched seeds.

### Recovery replays

Both replays use training seed 0 and the same held-out mission. Within each scene, all three policies share the initial layout and affected robot. At first crate contact, one angle is sampled from the interval from −90° to 90° and held for 75 actions. The dashed gray arrow shows the force before rotation, and the solid orange arrow shows the applied force direction.

The dotted line tracks the **distance between the crate and goal centers** in simulator units. A shrinking gap shows progress. We count recovery when the angular fault triggers and VMAS records delivery by action 300. The matched nominal trial shows how delivery time changed for the same policy and scene.

<div align="center">

| Scene | Starting gap | Control | Jitter | Persistent |
| --- | ---: | --- | --- | --- |
| 48 | 0.62 | 90 → timeout | 91 → timeout | 95 → **92** |
| 2 | 0.43 | 76 → **119** | 82 → timeout | 80 → timeout |

</div>

Each policy cell shows delivery actions **without added angular noise → with angular noise**. Timeout means the crate missed the 300-action deadline.

**Scene 48.** Persistent delivered five actions after the fault window ended.

![Scene 48, where the persistent-trained team recovers](results/model_random/training/db_v2_test/visualizations/contact_hold75_s0_scene48_distance.gif)

**Scene 2.** Control delivered 22 actions after the fault window ended and 43 actions later than in its nominal trial.

![Scene 2, where the control team recovers](results/model_random/training/db_v2_test/visualizations/contact_hold75_s0_scene2_distance.gif)

All three policies delivered in the nominal version of both scenes. The replays show how recovery can vary by scene and policy even when the crate starts close to the goal.

### Code and references

- [Corrected scenario database](results/database/manifest.csv) · [Training and evaluation](experiments/model_random/database_noise.py) · [Statistical report](experiments/model_random/section7_report.py) · [Replay renderer](experiments/model_random/trained_visualization.py)
- Yu et al. (2022), [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://papers.nips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html), NeurIPS.
- Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Bettini et al. (2022), [VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning](https://arxiv.org/abs/2207.03530).

---

## 8. Geometry-aware MAPPO — State-dependent and temporally correlated actuator noise

Previous section tested directional-noise training on open floor. Persistent training showed a smaller drop from nominal delivery alongside a lower absolute delivery rate under noise.  In this experiment, we use the same force-rotation model on the four-robot missions in Juliette’s database as a pivot. In particular, we fine-tune separate MAPPO policies for open floor, doorway, and corner. Can a team recover when a directional fault starts just as the crate reaches a doorway or begins a turn? We vary both **the physical milestone that starts the fault** and **how long its direction persists**.

### Geometry-dependent fault onset and learning

We use the same MAPPO actor, centralized critic, PPO update, and magnitude-preserving force rotation as in Section 7. Doorway and corner policies also receive local observations of the relevant geometry.

The **fault onset** $\tau_{g,m}$ is the first action index at which the crate reaches milestone $m$ in geometry $g$. Let $M_{g,m}(s_t)$ equal 1 when the simulator state $s_t$ satisfies that milestone condition.

```math
\tau_{g,m}=\inf\left\{t\geq 0 \mid M_{g,m}(s_t)=1\right\}.
```

For each scheduled training burst, we choose uniformly among four onset modes: a random action index from 0 to $H_g - 75$, or one of the geometry’s three milestones. Here $H_g$ is the action limit. If the chosen milestone is never reached before the episode ends, the fault never starts. Two policies can therefore start in the same scene and experience the fault at different action counts.

Control adds no angular noise. In jitter and persistent training, a 75-action burst is scheduled with probability 0.75, with an angle bound of 45° or 90° chosen with equal probability. Jitter redraws the angle every action ($h = 1$), while persistent holds each draw for 15 actions ($h = 15$). Native drive faults take priority.

For each geometry and seed (0, 1, and 2), all three arms start from the **same geometry-specific plain MAPPO actor**. This gives 27 fine-tuned policies, each trained for 100 additional rounds with entropy coefficient 0.003. The effective budget is 990,000 environment frames per policy on open floor and doorway, and 1,000,000 for corner.

### Geometry-aware fine-tuning curves

<p align="center">
  <img src="results/model_random/geometry_noise/db_v2_test/analysis/learning_curves.png" alt="Section 8 fine-tuning delivery curves for open floor, doorway, and corner" width="800">
</p>

Each panel tracks delivery during fine-tuning for one geometry. The horizontal axis counts additional frames after initialization from the geometry-specific plain MAPPO checkpoint. Lines show trailing 10-round means, and shading shows one standard deviation across the three matched seeds.

[Fine-tuning summary by geometry, arm, and seed](results/model_random/geometry_noise/db_v2_test/analysis/learning_summary.csv)

### Held-out benchmark

Each geometry evaluates nine fine-tuned policies and three plain MAPPO references on the same held-out scenes. Each policy runs five scenes per mission under one nominal condition and nine angular conditions. The angular conditions cross three onset milestones with holds of 1, 15, and 75 actions at a ±90° angle bound. Hold 75 tests persistence beyond either noise-training setting.

<div align="center">

| Geometry | Onset milestones | Action limit | Missions | Rollouts |
| --- | --- | ---: | ---: | ---: |
| Open floor | First contact, 50% progress, 80% progress | 300 | 4 | 2,400 |
| Doorway | First contact, door entry, door straddle | 300 | 48 | 28,800 |
| Corner | First contact, turn entry, mid-turn | 500 | 64 | 38,400 |
| **Total** | | | **116** | **69,600** |

</div>

### Results

**The effect of persistence depended on the onset milestone.** Let $T_h$ be the delivery action under an angle hold of $h$ actions, with $T_h=+\infty$ if delivery does not occur by the geometry-specific action limit $H_g$. For a fixed training arm, geometry $g$, and milestone $m$, define

```math
\begin{aligned}
T_h^{\mathrm{cap}} &= \min\{T_h,H_g\}, \\
\Delta T_{g,m} &= \mathrm{mean}\left(T_{75}^{\mathrm{cap}} - T_1^{\mathrm{cap}}\right).
\end{aligned}
```

We compute the difference on the same policy and held-out scene, average the paired differences within each training seed, and then average across seeds. A positive $\Delta T_{g,m}$ means the 75-action hold increased capped delivery time. The table shows this contrast for the control arm at first contact.

We pair the two holds on the same policy and held-out scene, then compute the contrast across matched training seeds. A positive value means hold 75 added capped delay. The table shows this contrast for the control arm at first contact.

<div align="center">

| Geometry | Difference in capped delay (actions) | Exploratory 95% interval |
| --- | ---: | ---: |
| Open floor | **−5.22** | [−7.51, −2.92] |
| Doorway | **−2.32** | [−3.59, −1.05] |
| Corner | +6.65 | [−3.40, +16.70] |

</div>

Doorway shows a reversal within the same geometry. At **door straddle**, hold 75 added **0.78 actions** relative to hold 1 (interval **[0.45, 1.11]**). The intervals use **three paired training seeds**. Comparisons across geometries are descriptive because the mission banks, deadlines, and initial actors differ.

<p align="center">
  <img src="results/model_random/geometry_noise/db_v2_test/analysis/capped_delay.png" alt="Additional capped delivery delay by geometry, fault milestone, and angle hold" width="800">
</p>

**Fault exposure matters when interpreting small effects.** Door entry and turn entry exposed the selected robot in more than 93% of trials across policy arms. Open-floor 80% progress exposed none. All pooled hold-75 delivery-loss reduction intervals for jitter and persistent versus control included zero. The benchmark leaves the benefit of noise-aware fine-tuning uncertain.

<p align="center">
  <img src="results/model_random/geometry_noise/db_v2_test/analysis/fault_exposure.png" alt="Fraction of trials in which the angular fault actually took effect" width="800">
</p>

[Nominal delivery chart](results/model_random/geometry_noise/db_v2_test/analysis/nominal_success.png) · [Delivery-loss chart](results/model_random/geometry_noise/db_v2_test/analysis/fault_cost.png) · [Full report and tables](results/model_random/geometry_noise/db_v2_test/analysis/RESULTS.md)

### Post-fault recovery with MCTS

An angular fault can leave the crate misaligned with a doorway or corner even after normal actuation resumes. We tested whether short-horizon planning helps the same frozen, geometry-trained MAPPO policy recover on a matched scene.

After the 75-action fault ended, Monte Carlo tree search (MCTS) simulated adjustments of $0^\circ$, $-25^\circ$, or $+25^\circ$ to the robots’ commanded forces in five-action blocks. It used nine simulations per replan, looked ahead up to 15 actions, and applied the first selected adjustment before replanning. Search was active for up to 40 actions after fault release.

For a simulated rollout of length $L$, let $d_0$ and $d_L$ be the initial and final remaining route distances. If delivery occurs at simulated action $j$, the score rewards earlier delivery. Otherwise, it rewards progress along the route.

```math
S =
\begin{cases}
1 + (L-j)/L, & \text{if delivered at action } j, \\
\mathrm{clip}\!\left(
\dfrac{d_0-d_L}{\max(d_0, 0.1)}, -1, 0.99
\right), & \text{otherwise}.
\end{cases}
```

After trying each adjustment at a node, search selected branches using
$\overline{S}(v,a) + \sqrt{2\log N(v)/N(v,a)}$, where $\overline{S}(v,a)$ is the mean simulated score and $N(v)$ and $N(v,a)$ count visits to the node and branch. The executed root adjustment was the one with the highest mean score.

**Held-out MCTS results.** We compared frozen MAPPO with and without post-fault MCTS on 12 matched seed–scene pairs per geometry. Search ran on 11 doorway pairs and all 12 corner pairs.

<p align="center">
  <img src="results/model_random/geometry_noise/db_v2_mcts/test/mcts_vs_mappo.png" alt="Held-out delivery gains and mean capped actions saved by post-fault MCTS" width="800">
</p>

<div align="center">

| Geometry | Frozen MAPPO | MAPPO + MCTS | Delivery gain | Mean capped actions saved |
| --- | ---: | ---: | ---: | ---: |
| Doorway | 5/12 (41.67%) | 6/12 (50.00%) | +8.33 pp | 2.00 |
| Corner | 8/12 (66.67%) | 9/12 (75.00%) | +8.33 pp | 0.17 |

</div>

MCTS rescued **1 of 7 baseline timeouts at the doorway (14.3%)** and **1 of 4 at the corner (25.0%)**. Every baseline delivery still succeeded with MCTS. Both rescues came from seed 0, so the delivery gains reflect one pair per geometry.

The doorway rescue accounted for all 24 capped actions saved across its 12 pairs. In the corner, the rescue saved 16 actions, while the remaining pairs added 14 actions in total. Mean wall-clock planning time per evaluated pair was **3.62 s for doorway** and **12.81 s for corner**.

[Planner implementation](experiments/model_random/geometry_mcts.py) · [Held-out summary](results/model_random/geometry_noise/db_v2_mcts/test/mcts_summary.csv) · [Paired episodes](results/model_random/geometry_noise/db_v2_mcts/test/paired_episodes.csv)

[Planner implementation](experiments/model_random/geometry_mcts.py) · [Development summary](results/model_random/geometry_noise/db_v2_mcts/dev/mcts_summary.csv) · [Paired episodes](results/model_random/geometry_noise/db_v2_mcts/dev/paired_episodes.csv)

### Four successful deliveries per geometry

Within each GIF, plain MAPPO, control, jitter, and persistent share the same training seed, starting scene, and affected robot. The orange marker identifies the affected robot during the disturbance. The dashed and solid arrows show force directions before and after rotation. Every panel experienced the full **75-action fault** and reached the goal. These scenes were selected to illustrate successful recovery.

<div align="center">

| Geometry / fault onset | Seed / scene | Plain MAPPO | Control | Jitter | Persistent |
| --- | --- | ---: | ---: | ---: | ---: |
| Doorway / door entry | 0 / 1 | 217 | 210 | 213 | 217 |
| Corner / turn entry | 0 / 2 | 343 | 177 | 345 | 342 |
| Open floor / 50% progress | 1 / 3 | 276 | 275 | 275 | 274 |

</div>

Values are delivery actions. The fault can start at different actions within the same scene because each policy reaches the milestone at its own pace.

![Doorway recovery after a fault at door entry](results/model_random/geometry_noise/db_v2_test/four_policy_deliveries/doorway_four_policy_delivery.gif)

![Corner recovery after a fault at turn entry](results/model_random/geometry_noise/db_v2_test/four_policy_deliveries/corner_four_policy_delivery.gif)

![Open-floor recovery after a fault at 50% progress](results/model_random/geometry_noise/db_v2_test/four_policy_deliveries/open_four_policy_delivery.gif)

[Exact replay cases](results/model_random/geometry_noise/db_v2_test/four_policy_deliveries/four_policy_replay_cases.csv)

<!-- refreshed-mappo-references:start -->
### Refreshed plain MAPPO references

We retrained three plain four-robot MAPPO references per geometry on the corrected database. Doorway and corner used the vectorized CPU collector. Open floor used the standard collector. The original and refreshed references were evaluated on the same 17,400 held-out rollout conditions per generation, matched by training seed, mission, scene index, onset, angle bound, and hold. Each mission contributed five scenes. The angle bound was ±90°.

#### Nominal delivery

| Geometry | Original success | Refreshed success | Change (pp) | Matched rollouts across all conditions |
| --- | ---: | ---: | ---: | ---: |
| Open floor | 66.67% | 66.67% | 0.00 | 600 |
| Doorway | 31.11% | 30.69% | −0.42 | 7,200 |
| Corner | 58.02% | 47.29% | −10.73 | 9,600 |

#### Delivery under angular disturbance

Arrows show original → refreshed. Delivery rates average three training seeds and include every scheduled rollout. The exposure columns show the share of refreshed rollouts with an applied disturbance. Positive capped actions mean hold 75 took longer than hold 1, with timeouts capped at the geometry’s deadline.

| Geometry | Fault onset | Hold 1 delivery | Hold 15 delivery | Hold 75 delivery | Hold 75 − hold 1 (pp) | Refreshed exposure (hold 1 / 75) | Refreshed capped actions (75 − 1) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open floor | Contact | 61.67% → 63.33% | 71.67% → 70.00% | 68.33% → 63.33% | +6.67 → 0.00 | 100.00% / 100.00% | −4.82 |
| Open floor | 50% progress | 61.67% → 61.67% | 66.67% → 63.33% | 51.67% → 55.00% | −10.00 → −6.67 | 70.00% / 70.00% | +2.48 |
| Open floor | 80% progress | 66.67% → 66.67% | 66.67% → 66.67% | 66.67% → 66.67% | 0.00 → 0.00 | 0.00% / 0.00% | 0.00 |
| Doorway | Contact | 29.58% → 30.14% | 32.36% → 33.75% | 32.22% → 30.69% | +2.64 → +0.56 | 100.00% / 100.00% | −1.57 |
| Doorway | Door entry | 31.39% → 31.39% | 31.67% → 31.67% | 29.72% → 30.14% | −1.67 → −1.25 | 90.97% / 90.97% | +0.24 |
| Doorway | Door straddle | 30.42% → 30.14% | 30.00% → 29.44% | 29.44% → 28.06% | −0.97 → −2.08 | 43.47% / 43.47% | +0.60 |
| Corner | Contact | 57.40% → 46.98% | 56.67% → 46.56% | 53.96% → 46.67% | −3.44 → −0.31 | 100.00% / 100.00% | +2.53 |
| Corner | Turn entry | 58.44% → 47.50% | 55.42% → 48.44% | 56.98% → 46.46% | −1.46 → −1.04 | 98.44% / 98.44% | +4.44 |
| Corner | Mid-turn | 57.60% → 47.08% | 57.19% → 46.04% | 57.50% → 46.04% | −0.10 → −1.04 | 65.42% / 65.42% | −0.23 |

Open-floor nominal delivery stayed at 66.67%. The hold-75 delivery penalty at 50% progress persisted after the refresh (−10.00 → −6.67 pp). The fault was never applied at 80% progress in either run, so that stage provides no observations of recovery under disturbance.

Doorway nominal delivery changed by −0.42 pp. At door straddle, hold 75 reduced delivery in all three refreshed seeds. Mean delivery was 30.14% at hold 1 and 28.06% at hold 75, with 43.47% exposure.

Corner nominal delivery fell by 10.73 pp on average. The seed-level changes were −45.31, −9.06, and +22.19 pp. At turn entry, hold 75 reduced refreshed delivery by 1.04 pp and increased capped time by 4.44 actions. The corner comparison is descriptive across three seeds and cannot isolate the collector’s effect.

This evaluation extends the plain references for the [original geometry-aware fine-tuning study](results/model_random/geometry_noise/db_v2_test/analysis/RESULTS.md). The original control, jitter-trained, and persistent-trained arms provide the comparative evidence about training with directional noise.
<!-- refreshed-mappo-references:end -->

### Code and references

- Juliette Michielsen, [Corrected scenario benchmark](https://github.com/juliettemichielsen/Reinforcement-Learning-Project/blob/d8acdaf/README.md) · [Mission manifest](results/database/manifest.csv).
- [Geometry training and evaluation](experiments/model_random/geometry_noise.py) · [Statistical analysis](experiments/model_random/geometry_analysis.py) · [Replay generator](experiments/model_random/geometry_success_showcase.py).
- Yu et al. (2022), [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://proceedings.neurips.cc/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html), NeurIPS.
- Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Bettini et al. (2022), [VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning](https://arxiv.org/abs/2207.03530).
- Tessler, Efroni, and Mannor (2019), [Action Robust Reinforcement Learning and Applications in Continuous Control](https://proceedings.mlr.press/v97/tessler19a.html), ICML.