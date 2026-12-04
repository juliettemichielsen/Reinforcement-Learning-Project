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



## SCENARIO 2: Doorway

Robots push the crate through a door in a wall to a goal on the other side. Robots and crate always start left of the wall, and the goal is always on the right. Fault options (`n_faulty`, `fault_mode`, ...) work the same as in `FaultyTransport`.

**Files**
- `transport/doorway.py`: the `DoorwayTransport` environment. The wall is a row of fixed round posts, because a solid box wall let the crate pass through in VMAS 1.5.
- `experiments/scenarios/doorway_check.py`: draws example missions and tests whether the task can be done at different door widths.
- `experiments/scenarios/doorway_watch.py`: plays one mission as an animation, or saves it as a GIF.

**Settings**

| Setting | Meaning | Default |
|---|---|---|
| `door_width` | width of the gap (crate is 0.3 wide) | 0.6 |
| `door_y` | height of the door centre | 0.0 |
| `mirror` | flip the layout top/bottom | False |
| `obs_door` | add the door position to each robot's observation (2 extra inputs) | False (keeps the 11 inputs, so existing policies load) |

**Scenario IDs**

`door_w0.60_y0.30_m0_s3` means door width 0.60, door centre at y=0.30, not mirrored, seed 3. The same ID always rebuilds the same mission:
```python
from transport.doorway import make_doorway_env
env = make_doorway_env("door_w0.60_y0.30_m0_s3", num_envs=100)
```

**Commands** (from the repo root)
```
python -m experiments.scenarios.doorway_check                  # full check, about 10 min
python -m experiments.scenarios.doorway_check --episodes 30    # quick check
python -m experiments.scenarios.doorway_watch                  # watch the trained baseline
python -m experiments.scenarios.doorway_watch --who push       # watch the hand-written pusher
python -m experiments.scenarios.doorway_watch --id door_w0.45_y0.30_m1_s2 --save door.gif

python -m experiments.scenarios.doorway_watch --id door_w0.90_y0.30_m2_s1  # mirror left-right
```
The check saves `results/scenarios/doorway_layouts.png` and `doorway_feasibility.csv`.

**Feasibility, nobody broken** (share of 100 episodes where the crate reached the goal within 300 steps)

| Door width | Trained baseline | Best hand-written pusher |
|---|---|---|
| 0.90 | 0.59–0.62 | 0.39 |
| 0.60 | 0.39–0.40 | 0.28 |
| 0.45 | 0.24–0.27 | 0.21 |
| 0.35 | 0.16–0.19 | 0.14 |
| 0.25 (narrower than crate) | 0 | 0 |

Mirrored missions give the same results. The baseline was trained on an open floor and can't see walls, so it often jams the crate against the edge of the door. Training with `obs_door=True` is the next step.