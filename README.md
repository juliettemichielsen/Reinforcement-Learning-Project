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



#############################################################################
## SCENARIO 2: Doorway


Robots push the crate through a door in a wall to a goal on the other side. The crate can only get through the door. Broken-robot options (`n_faulty`, `fault_mode`, ...) work the same as in `FaultyTransport`.

**Files**
- `transport/doorway.py`: the `DoorwayTransport` environment. The wall is a row of fixed round posts, because a solid box wall let the crate pass through in VMAS 1.5.
- `experiments/scenarios/doorway_check.py`: measures how often a team gets the crate through the door and to the goal, alongside two hand-written pushers (no learning, fixed rules): `push_direct` pushes straight at the goal, and `push_door` lines the crate up with the door first.
- `experiments/scenarios/doorway_watch.py`: plays one mission as an animation, or saves it as a GIF.
- `transport/train.py --scenario doorway`: trains a team in the doorway (MAPPO, same as the open floor).

**Settings**

| Setting | Meaning | Default |
|---|---|---|
| `door_width` | width of the gap (crate is 0.3 wide) | 0.6 |
| `door_y` | height of the door centre | 0.3 in train.py, 0.0 in doorway.py |
| `mirror` | 0 = original, 1 = top/bottom flip, 2 = left/right flip (start on the right), 3 = both, -1 = random each episode (for training) | 0 (-1 in train.py) |
| `obs_door` | add the door position to each robot's observation (2 extra inputs) | False |
| `path_reward` | measure progress along the path through the door (crate → door → goal) instead of in a straight line to the goal | True |

**Scenario IDs**

`door_w0.60_y0.30_m2_s3` means door width 0.60, door centre at y=0.30, layout 2 (left/right flip), seed 3. The same ID always rebuilds the same mission:
```python
from transport.doorway import make_doorway_env
env = make_doorway_env("door_w0.60_y0.30_m2_s3", num_envs=100)
```

**Test and watch**
```
python -m experiments.scenarios.doorway_check                                      # baseline, all widths and layouts (~20 min)
python -m experiments.scenarios.doorway_check --episodes 30                        # quick check
python -m experiments.scenarios.doorway_check --run door_healthy --no_draw         # test another trained team
python -m experiments.scenarios.doorway_check --n_faulty 1 --fault_mode adversarial --no_draw   # with one wrong-way robot

python -m experiments.scenarios.doorway_watch                                      # watch the baseline
python -m experiments.scenarios.doorway_watch --who push                           # watch the hand-written pusher
python -m experiments.scenarios.doorway_watch --who door_healthy --id door_w0.45_y0.30_m2_s1
python -m experiments.scenarios.doorway_watch --n_faulty 1 --fault_mode adversarial   # broken robot shown in orange
python -m experiments.scenarios.doorway_watch --save door.gif                      # save a GIF instead of a window
```
Results are saved to `results/scenarios/doorway_<team>.csv` (plus `_<n><fault>` with broken robots), and the layout picture to `results/scenarios/doorway_layouts.png`.

**Train** (starts from the open-floor baseline; the 2 door inputs start at zero so it begins identical to the baseline)
```
python -m transport.train --scenario doorway --obs_door --p_fault 0 --init_actor runs/baseline/policy.pt --init_actor_pad --lr 1e-4 --n_iters 200 --run_name door_path
```

**Results so far** 
(share delivered within 300 steps, 100 episodes per layout, averaged over the four layouts, nobody broken)

| Door width | Hand-written pusher | Baseline (open floor) | door_healthy (doorway, straight-line reward) | door_path (doorway, path reward) |
|---|---|---|---|---|
| 0.90 | 0.39 | 0.60 | 0.64 | **0.71** |
| 0.60 | 0.26 | 0.39 | 0.43 | **0.54** |
| 0.45 | 0.22 | 0.25 | 0.32 | **0.38** |
| 0.25 (narrower than crate) | 0 | 0 | not tested | not tested |

All three trained teams start from the open-floor baseline and train for 200 rounds (2M steps) in the doorway with `--obs_door`. The baseline can't see walls and often jams the crate against the edge of the door. Training with the straight-line reward helped only a little, because lining the crate up with the door lost points. Measuring progress along the path through the door (`path_reward`, `door_path`) gave the best team at every width, ahead of `door_healthy` in all 12 width-and-layout combinations.

With one broken robot, the baseline delivers about 0.29–0.49 if it's frozen and 0.09–0.15 if it pushes the wrong way (door widths 0.45–0.9).

Per-layout numbers: `results/scenarios/doorway_door_healthy.csv`, `results/scenarios/doorway_door_path.csv`.




#############################################################################
## SCENARIO 3: Corner

Robots push the crate along an L-shaped corridor and around a 90° turn to a goal in the second leg. The walls are rows of fixed round posts, like the doorway wall, and the arena edge closes the far ends of the corridor. Broken-robot options (`n_faulty`, `fault_mode`, ...) work the same as in `FaultyTransport`.

**Files**
- `transport/corner.py`: the `CornerTransport` environment.
- `experiments/scenarios/corner_check.py`: measures how often a team gets the crate round the turn and to the goal, alongside two hand-written pushers (no learning, fixed rules): `push_direct` pushes straight at the goal, and `push_corner` drives the crate into the corner first, then up the second leg.
- `experiments/scenarios/corner_watch.py`: plays one mission as an animation, or saves it as a GIF.
- `transport/train.py --scenario corner`: trains a team in the corner (MAPPO, same as the open floor and the doorway).
- `tests/test_corner.py`: checks scenario IDs, mirrors, that the crate never passes through a wall, the impossible case, the extra observation and partial resets.

**Settings**

| Setting | Meaning | Default |
|---|---|---|
| `width` | width of the first leg (crate is 0.3 wide) | 0.7 |
| `exit_width` | width of the second leg, i.e. the room to turn into. Narrower than the crate = impossible | same as `width` |
| `crate_length` | crate length (width stays 0.3). A long crate has to rotate in the turn | 0.3 |
| `mirror` | 0 = turn up (left turn), 1 = turn down (right turn), 2 = start on the right and turn up (right turn), 3 = both flips (left turn), -1 = random each episode (for training) | 0 (-1 in train.py) |
| `obs_corner` | add the corner position to each robot's observation (2 extra inputs) | False |
| `path_reward` | measure progress along the corridor (crate → corner → goal) instead of in a straight line to the goal | True |
| episode length | the turn takes longer, so corner missions get 500 steps (doorway and open floor: 300) | 500 |

In train.py the settings are `--corner_width`, `--exit_width`, `--crate_length`, `--mirror` and `--obs_corner`.

**Scenario IDs**

`corner_w0.70_e0.45_l0.50_m1_s3` means first leg 0.70 wide, second leg 0.45 wide, crate length 0.50, layout 1 (turn down), seed 3. The same ID always rebuilds the same mission:
```python
from transport.corner import make_corner_env
env = make_corner_env("corner_w0.70_e0.45_l0.50_m1_s3", num_envs=100)
```
The seed is applied when the environment is built, so build and reset one environment before building the next (this holds for doorway IDs too).






#############################################################################
## SCENARIO DATABASE


One table where **each row is one mission**, described completely enough that anyone can rebuild exactly that mission and test any team on it. Everyone tests on the same missions, so teacher-student and demonstrations are compared fairly.

**Files**
- `results/database/manifest.csv`: the database (9,504 rows). Freeze it (commit it) before anyone trains on it.
- `experiments/database/generate.py`: creates the database from a grid of settings.
- `experiments/database/run.py`: tests a team (hand-written or trained) on chosen rows and logs every episode.
- `transport/database.py`: reads rows and builds a mission from a row (`make_env(row)`).
- `transport/scheduled.py`: the environments behind it. Faults start on a chosen robot at a chosen step or moment, and there is noise on actions and states. Works for the open floor, doorway and corner.
- `tests/test_database.py`: checks the row format, splits, fault timing, robot choice and noise.


**Columns**

| Column | Example | Meaning |
|---|---|---|
| `id` | `corner_w0.70_e0.45_l0.50_m1_r4_partial-closest-turn_mid-perm_a0.00s0.00_s4` | built from the other columns |
| `env` | `open` / `doorway` / `corner` | |
| `geometry` | `width=0.70;exit_width=0.45;crate_length=0.50;mirror=1` | doorway: `door_width;door_y;mirror`, open: empty |
| `robots` | `4` / `8` | team size |
| `faults` | `frozen\|closest\|turn_entry\|perm;adversarial\|closest\|turn_mid\|perm` | `healthy`, or up to 2 faults `type\|robot\|start\|duration` |
| `noise` | `action=0.10;state=0.02` | noise on each push (fraction of max force) and on everything a robot sees |
| `seed` | `4` | fixes the starting positions |
| `split` | `train` / `dev` / `test` / `heldout` / `excluded` | |


**Faults:** `type|robot|start|duration`
- type: `frozen`, `random`, `adversarial` (pushes the wrong way), `partial` (half power)
- robot: a number, `closest` (the healthy robot closest to the crate when the fault starts) or `farthest` (a bystander, as a control)
- start: `step:N`, `contact` (a robot first touches the crate), `progress:0.5` (half of the route done), doorway: `door_near` / `door_entry` / `door_straddle`, corner: `turn_entry` / `turn_start` / `turn_mid`
- duration: `perm` or a number of steps


**Starting positions are shared:** rows that differ only in faults or noise start from exactly the same positions (the noise has its own random generator), so a faulted row can be compared with its healthy twin.


**Splits:** decided by the seed. Seeds 0–2 are train, 3 is dev (for choosing settings), 4–5 are test, so test rows are familiar layout types with fresh starting positions. A layout, its mirrors and its healthy/faulted/noisy versions always share a split. Three held-out combinations never appear in training: `heldout` in test seeds, `excluded` (never used) in train/dev seeds.
1. Tight doorway (≤ 0.45), the pusher nearest the crate fails just before or at entry
2. Long crate in a tight corner, a pusher drops to half power halfway round
3. A temporary fault halfway round the corner

Training may include their parts in other combinations (tight doors, long crates, half power, temporary faults elsewhere).


**Make the database**
```
python -m experiments.database.generate                          # default grid -> results/database/manifest.csv
python -m experiments.database.generate --print_default > grid.json   # copy the grid, edit it, then:
python -m experiments.database.generate --config grid.json
```

**Test a team on it**
```
python -m experiments.database.run --split test --sample 30                       # hand-written pusher, 30 random test rows
python -m experiments.database.run --who baseline --split test --env open         # trained team from runs/baseline
python -m experiments.database.run --who door_path --split test --env doorway --robots 4
python -m experiments.database.run --who baseline --split heldout                  # the held-out combinations
```
Each faulted row automatically gets its healthy twin run too. Results go to `results/database/<team>/`:
- `episodes.csv`: one line per episode: delivered, steps to delivery, for each fault whether it started (before delivery), at which step and on which robot, and whether the crate went through the door / round the turn.
- `summary.csv`: one line per row: delivery rate, mean steps, how often each fault started, the healthy twin's delivery rate, and `fault_cost` (healthy minus faulted).

