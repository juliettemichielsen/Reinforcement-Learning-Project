# Robots That Cover for Broken Teammates

**ELEN E6885 Reinforcement Learning: Final Project**
Team: Julie, Lei Chi, William Deng

## The idea in one paragraph

Four robots have to push a box into a green goal circle together. During
training, some robots are randomly "broken": they freeze, move randomly, or
push the box the wrong way. We want to know: **can the healthy robots learn to
pick up the slack?** And does it help if they know which teammates are broken?

![success rate drops as more robots break](results/success_vs_faults.png)

## How the robots learn (short version)

- Each robot has the same small neural network (its "brain"). It looks at where
  the robot, the box and the goal are, and outputs which way to push.
- Robots earn **points** when the box moves toward the goal and lose points when
  it moves away. They get a small bonus for getting into position behind the box.
- They play thousands of games at once. After each round, moves that earned
  more points than expected become more likely, and bad moves less likely.
  This method is called **MAPPO** (Multi-Agent PPO).
- Broken robots ignore their brain, and we leave them out of the learning,
  since their moves weren't really chosen by the brain.

## What's in this folder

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

## Setup (once)

```
pip install -r requirements.txt
```

To train on an NVIDIA GPU, also install the GPU version of PyTorch:

```
pip install torch --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.cuda.is_available())"
```

The second line should print `True`.

## Watch the robots

```
python watch.py --run baseline                                        # trained team, nobody broken
python watch.py --run baseline --n_faulty 1                           # one robot frozen (red X)
python watch.py --run baseline --n_faulty 1 --fault_mode random       # broken robot wanders
python watch.py --run baseline --n_faulty 1 --fault_mode adversarial  # broken robot pushes back
python watch.py --policy random                                       # untrained robots
python watch.py --policy push                                         # simple hand-written rules
```

Options you can mix:
- `--n_faulty 0` to `3`: how many robots are broken
- `--fault_mode frozen|random|adversarial`: how they misbehave
- `--seed 4`: a different starting layout
- `--save demo.gif`: save a GIF instead of showing a window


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



## Changes we made to the original VMAS task

- **Lighter, bigger box** (mass 10, size 0.3 x 0.3 instead of 50 and 0.15 x 0.15).
  With the original box, four robots could barely move it, so they never succeeded.
- **Bonus for getting behind the box.** Without it, robots rammed the box from
  the goal side and pushed it away, and training failed.
- **Broken robots** with three behaviours: frozen, random, adversarial.