# Does practicing with faults teach a student to recover?

Four robots have 900 actions to deliver a crate. Each policy faced the same 400 new layouts, first with all robots healthy and then with drive failures. The two unfamiliar schedules gave one robot an opposing drive for 150 actions or two robots opposing drives for 75 actions. We averaged these two schedules equally and counted unfinished deliveries as 900 actions. The results below average five paired training seeds.

| How the student trained | Teacher frames | Mean actions under the unfamiliar faults | Delivered by action 300 |
|---|---:|---:|---:|
| Direct MAPPO | — | 610.2 | 19.8% |
| Healthy-only teacher | 3.6M | 603.4 | 19.7% |
| Fault-trained teacher | 3.6M | 593.3 | 20.8% |
| Healthy-only teacher | 6.6M | 498.1 | 31.4% |
| Fault-trained teacher | 6.6M | 495.6 | 31.8% |

Every student trained for 1.2M frames in this table. Teachers used additional training frames and a common bank of healthy pushing demonstrations. The local student chose every action with its own observations.

Under the unfamiliar faults, students of longer-trained teachers finished 112–115 actions sooner than direct MAPPO. Doubling student practice from 600k to 1.2M frames saved another 7–12 actions with the longer-trained teachers. The paired intervals for these four improvements exclude zero. Both kinds of longer-trained teacher also improved healthy delivery. [Matched budget and direct-training comparisons](budget_and_direct_contrasts.csv)

The primary comparison asks how much extra time the faults cost on the same layouts. The faults added 188.7 actions for students of healthy-only teachers and 187.8 actions for students of fault-trained teachers. The estimated benefit of teacher fault experience was 0.9 actions saved (paired 95% interval −24.6 to +26.3). The experiment supports a general crate-handling benefit from teaching. Transfer of a distinct recovery skill remains uncertain. These intervals describe variation over training seeds on this fixed layout bank. [Paired effects](full_effects.csv) · [Scores for each seed and condition](full_scores.csv)

The shared 20M starting policy delivered 53.0% of healthy crates by action 300 on the development layouts. The 1.87M checkpoint from the same run delivered 65.5%. Both teacher groups used the planned final checkpoint. The development table pairs all six checkpoints on one row per layout. Each value is the first delivery action, with 901 marking an unfinished delivery. [Development-layout outcomes](healthy_development_delivery.csv)

## Rebuild the tables

From the repository root, with the project dependencies installed, run the following. The archive contains the recorded first-delivery action, checkpoint hash, layout and affected robots for all 112,000 rollouts. Action 901 records an unfinished episode.

```sh
python -m zipfile -e results/extended_training/episodes.zip position_study/extended_training/holdout_900
python -m experiments.extended_training.report
```

The three regenerated tables appear in `position_study/extended_training/holdout_900/`. To retrain the policies, use the [training protocol](../../experiments/extended_training/README.md).
