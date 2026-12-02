# Robots That Cover for Broken Teammates

## Teacher and student experiments

Four robots learn to deliver a crate when a teammate's drive fails. With the same student training budget, students of longer-trained teachers delivered about 12 percentage points more often than direct MAPPO under two unfamiliar fault schedules. Healthy-only and fault-trained teachers produced similar gains. [Extended results and episode data](results/extended_training/RESULTS.md)

Open [Robot_Team_Recovery.html](Robot_Team_Recovery.html) in a browser from a downloaded checkout to explore the illustrated briefing. GitHub's file view shows its source.

| Experiment | Results |
|---|---|
| Can a local student learn the teacher's push? | [Student versus direct training](results/students/RESULTS.md) |
| Do explicit fault hints affect the student's response? | [Hints on and off](results/hint_ablation/RESULTS.md) |
| Does the teacher need to experience failures? | [Matched teacher comparison](results/teacher_exposure/RESULTS.md) |
| Does additional teacher or student practice help? | [Training budgets and direct controls](results/extended_training/RESULTS.md) |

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

## Files

| File | What it does |
| --- | --- |
| `faulty_transport.py` | The game itself: robots, box, goal, points, and which robots are broken |
| `train.py` | Teaches the robots. Saves the result in `runs/<name>/` |
| `evaluate.py` | Tests a trained team with 0, 1, 2, 3 broken robots and makes the plot |
| `watch.py` | Shows an animation of the robots |
| `runs/baseline/` | A team trained **without** broken robots |
| `runs/fault_trained/` | A team trained **with** 25% broken robots |
| `results/` | Test results (table + plot) |

The game is built on [VMAS](https://github.com/proroklab/vectorizedmultiagentsimulator),
a fast multi-robot simulator, and its "Transport" task.

## Watch the robots

A window opens with an animation. Blue circles = robots, red X = broken robot,
square = box (turns green when it reaches the goal), green circle = goal.

**1. Before learning vs. after learning**
```
python watch.py --policy random      # untrained robots: they flail, the box barely moves
python watch.py --policy push        # simple hand-written rules: go behind the box, push
python watch.py --run baseline       # trained robots: they learned this from points alone
```

**2. Break some robots**
```
python watch.py --run baseline --n_faulty 1                           # one robot frozen
python watch.py --run baseline --n_faulty 2                           # two frozen: slower, may not make it
python watch.py --run baseline --n_faulty 1 --fault_mode random       # broken robot wanders around
python watch.py --run baseline --n_faulty 1 --fault_mode adversarial  # broken robot pushes the box back
```

**3. Compare the two trained teams on the exact same situation**
```
python watch.py --run baseline      --n_faulty 1 --seed 3
python watch.py --run fault_trained --n_faulty 1 --seed 3
```

**4. Different layouts and longer episodes**
```
python watch.py --run baseline --n_faulty 1 --seed 7                  # new starting positions
python watch.py --run baseline --n_faulty 2 --steps 1000              # give a slow team more time
python watch.py --run baseline --n_faulty 2 --seed 2 --steps 1000 --fault_mode adversarial
```

**5. Save a GIF (for slides or the report)**
```
python watch.py --run baseline --n_faulty 1 --save demo.gif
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
python train.py --p_fault 0    --run_name baseline        # no broken robots
python train.py --p_fault 0.25 --run_name fault_trained   # 25% broken robots
```

Each run takes about 15 minutes on a 2-core CPU (faster on GPU). Progress prints
every iteration. The "success" column there is only a rough training number; use
`evaluate.py` for real results.

More experiments:

```
python train.py --p_fault 0.25 --obs_faults --run_name fault_oracle      # robots know who is broken
python train.py --p_fault 0.25 --no_mask    --run_name fault_nomask      # don't leave broken robots out of learning
python train.py --p_fault 0.25 --seed 1     --run_name fault_trained_s1  # repeat with another seed
```

## Test a team

```
python evaluate.py --runs baseline fault_trained
```

This creates `results/eval.csv` and `results/success_vs_faults.png`.


## Results so far (1 run each, CPU)

| Broken robots | Trained without faults | Trained with faults |
| --- | --- | --- |
| 0 | 68% | 41% |
| 1 frozen | 52% | 25% |
| 2 frozen | 37% | 16% |
| 3 frozen | 14% | 6% |
| 1 pushing the wrong way | 9% | 8% |

Success = the box reached the goal within 300 steps, over 200 test games.
For comparison, simple hand-written rules get about 38% with nobody broken.

So far, training with broken robots has **not** helped yet. Next steps: longer
GPU runs, several seeds, and letting robots know who is broken.

## Learning a recovery maneuver from demonstrations

See the [experiment protocol](DEMONSTRATION_STUDY.md) and [paired results](results/demonstrations/RESULTS.md) for the comparison on 400 fresh layouts.
