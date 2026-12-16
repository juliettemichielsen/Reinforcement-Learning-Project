# Experiment index

For the paper's 16M comparison, start with [matched](matched/README.md). For eight-robot transfer and independent pushers, use [extension](extension/README.md). Run Python modules from the repository root. The directories below are organized by study, and several share implementations.

## Benchmark and paper experiments

| Directory | What to use it for |
| --- | --- |
| [database](database/) | Generate the [mission manifest](../results/database/manifest.csv), train the early MAPPO controls and score four or eight robots. See the [benchmark guide](../docs/benchmark.md). |
| [handoff](handoff/README.md) | Inspect the [doorway contact rule](handoff/approach.py), [corner target changes](handoff/policies.py) and demonstrations. The original pilot used a different budget. |
| [longrun](longrun/README.md) | Find the [plain MAPPO trainer](longrun/plain.py) used by later studies. Its own [8M results](../docs/benchmark-results.md) are an earlier comparison. |
| [matched](matched/README.md) | Compare controllers at 12M and 16M with matched tuning budgets. The [training code](matched/train.py) includes the learned doorway correction. |
| [passage](passage/) | Measure entry, wall contact and throughput. Compare [fixed effort rules](passage/effort.py), including rear allocation. |
| [after_fault](after_fault/PROTOCOL.md) | Compare interventions after a shared approach, count rescues and losses, and score the [fixed rear controller](after_fault/benchmark.py). |
| [extension](extension/README.md) | Evaluate corner transfer, continue doorway training beyond 16M and repeat the comparison with [independent pushers](extension/contact_pushers.py). Also contains the effort and supervision studies. |

## Earlier experiments and diagnostics

These studies answer separate questions. Their deadlines, training budgets and layouts differ from the main comparison. You can skip them when reproducing the paper tables.

| Directory | Purpose |
| --- | --- |
| [scenarios](scenarios/) | Check layout feasibility and visualize scripted runs. |
| [team_size](team_size/sweep.py) | Vary robot and fault counts for the original open-floor policies. |
| [demonstrations](demonstrations/README.md) | Train a teacher with examples of recovery maneuvers. |
| [students](students/README.md) | Train a local policy to imitate a teacher. |
| [hint_ablation](hint_ablation/README.md) | Remove explicit fault hints from the teacher. |
| [teacher_exposure](teacher_exposure/README.md) | Vary whether a teacher experiences faults while training. |
| [extended_training](extended_training/README.md) | Extend the teacher and student study with longer deadlines and training. Doorway stopping decisions live in [extension](extension/PROTOCOL.md). |
