# Robots that cover for broken teammates

ELEN E6885 Reinforcement Learning · Cooperative transport in VMAS

Eight robots push a crate through a doorway. A teammate can freeze, lose power, move randomly, or push the wrong way. We study how a team can keep delivering when each robot sees only its local observations.

**With one shared pretrained pusher, contact residual PPO delivered 92.78% of test missions on Juliette's doorway benchmark at 24M scheduled steps.** Plain MAPPO delivered 60.09% at the same budget. Contact residual led across all five training seeds.

With [five independently pretrained pushers](docs/results.md#doorway-results-depend-on-the-pretrained-pusher), the 16M comparison was much closer. Contact residual averaged 60.48% and plain MAPPO 59.29%. The lead changed direction across pushers.

[Read the results](docs/results.md) · [Reproduce the experiments](experiments/extension/README.md) · [Understand the benchmark](docs/benchmark.md)

![Doorway delivery for four methods and paired controller comparisons on five separate pushers](results/extension/tables/doorway.png)

The left panel compares methods with a shared starting policy. The right panel asks a separate question. Can a learned controller help different pretrained pushers? It improved delivery for all five when allowed to adjust effort without waiting for a fault alarm.

## Start here

Run this command at the repository root with Python 3.12. It uses the standard library and reads the published CSVs. It checks the seed averages and stopping decisions without training or cloud access.

```sh
python3 -m experiments.extension.verify
```

To see how an opposing robot affects a simulated team, [replay a development mission](experiments/extension/README.md#replay-one-mission) with the included 16M weights.

| Task | Where to start |
| --- | --- |
| Inspect the 8,352 missions and fault schedules | [Benchmark guide](docs/benchmark.md) and [manifest](results/database/manifest.csv) |
| Train plain MAPPO on a CPU | [Fast collector](docs/benchmark.md#faster-cpu-training) |
| Compare MAPPO, MAPush, DAgger and residual controllers | [Matched training](experiments/matched/README.md) |
| Run the eight-robot corner comparison without training | [Paired evaluation](experiments/extension/README.md#compare-eight-robot-corner-policies) and [results](docs/results.md#learned-handoff-and-routed-residual-ppo-with-eight-robots) |
| Check transfer, training stability, label budgets and independent pushers | [Extended experiments](experiments/extension/README.md) |
| Inspect rescues and failures after opposition starts | [Paired study](experiments/after_fault/PROTOCOL.md) and [counts](results/after_fault/transitions.csv) |
| Measure wall contact and throughput | [Measurement code](experiments/passage/measure.py) and [results](results/deadline/passage.csv) |

The [8M report](docs/benchmark-results.md) and [12M and 16M report](docs/matched-results.md) document earlier experiments. Their methods and stopping rules differ from the follow-up studies.
