# Robots that cover for broken teammates

**Decentralized control for cooperative transport under actuator faults**

ELEN E6885 · Reinforcement Learning · VMAS

Four or eight robots push a crate across an open floor, through a doorway or around a corner. A robot can stop pushing, lose half its power, move randomly or actively oppose the team. We study how much a team can compensate using only local observations.

[Reproduce the paper](docs/paper.md) · [Explore the benchmark](docs/benchmark.md) · [Find an experiment](experiments/README.md) · [Load saved policies](docs/checkpoints.md)

## What we contributed

- **A matched fault benchmark.** The [simulator](transport/) and [scenario database](results/database/manifest.csv) specify which robot fails and when, including faults triggered during a maneuver. Each faulty mission has a healthy twin with the same starting positions. Of 8,352 generated missions, 448 are excluded to protect held-out combinations.
- **Decentralized control around obstacles.** We reuse a frozen MAPPO policy trained to push on an open floor. At a doorway, each robot [moves behind the crate and aligns it](experiments/handoff/approach.py). [PPO learns a bounded correction](experiments/matched/train.py) to its push. At a corner, a [learned handoff](experiments/handoff/policies.py) adjusts a temporary target and chooses when to switch to the goal. Neither controller receives fault labels or messages from other robots.
- **A way to separate delivery from compensation.** We compare healthy and faulty runs on identical starts. A [paired allocation study](docs/paper.md#paired-allocation) also holds the first 110 steps fixed to isolate the effect of assigning extra effort to rear robots.

## Main results

At 16M scheduled steps, the largest gain came at the doorway. Plain MAPPO failed before crossing on 42.2% of attempts. The fixed contact rule alone delivered 91.5%, so positioning explains most of the improvement.

| Test setting | Plain MAPPO | Our learned controller | Gain | Opposed, plain → ours |
| --- | ---: | ---: | ---: | ---: |
| Doorway · 8 robots | 56.5% | 92.5% contact residual | +36.0 pp | 51.0% → 76.8% |
| Corner · 4 robots | 76.4% | 96.2% handoff | +19.8 pp | 81.3% → 77.0% |
| Corner · 8 robots, transfer | 85.5% | 98.0% handoff | +12.5 pp | 96.1% → 91.1% |

Table 2 averages five training seeds with **one shared pretrained pusher**. Gains are percentage points (pp). The eight-robot corner uses four-robot weights without retraining. Opposed means the nearest robot pushes against the team from the first step. The [early profile](results/paper/profile_and_rear.csv) covers all six layout and team-size combinations.

**Where the advantage stops.** A fixed 1.6× rear boost reached 93.5% at the doorway. DAgger reached 96.9% and 98.3% at the two corners. Plain MAPPO led handoff under immediate corner opposition. With [five independently trained pushers](docs/results.md#doorway-results-depend-on-the-pretrained-pusher), the doorway advantage narrowed to 60.48% versus 59.29% and varied in sign. These results support a fixed-budget comparison. [Convergence remains unresolved](docs/results.md#how-far-did-training-progress).

## Reproduce the numbers

Run from the repository root with Python 3.12. The first command rebuilds Tables 1, 2, A1 and C1 and the Figure 2a comparisons. The second checks follow-up studies. Both use the standard library and saved scores.

```sh
python3 -m experiments.paper
python3 -m experiments.extension.verify
```

| Next step | Guide |
| --- | --- |
| Trace a result to its data or rerun a policy | [Paper guide](docs/paper.md) · [CPU setup](experiments/extension/README.md#set-up-the-cpu-environment) · [One-mission replay](experiments/extension/README.md#replay-one-mission) |
| Train plain MAPPO or compare baseline implementations | [Fast CPU collector](docs/benchmark.md#faster-cpu-training) · [MAPush, routed residual PPO and DAgger](experiments/matched/README.md#which-methods-are-comparable) |
| Inspect the ablations and follow-ups | [12M and 16M comparison](docs/matched-results.md) · [24M, stopping checks, wall contacts and transfer](docs/results.md) |
| Find earlier experiments | [Study index](experiments/README.md#earlier-experiments-and-diagnostics) · [8M report](docs/benchmark-results.md) |

## Project team

Juliëtte Michielsen developed the VMAS environments, faults and scenario database. Lei Chi developed the decentralized controllers, policy comparisons and matched recovery studies. William Deng studied fault curricula and matched exposure, Changyoon Seuk studied angular action errors, and Stephanie Samaha developed attention-based critics. The reproduction guide covers the benchmark and controller comparisons published here.
