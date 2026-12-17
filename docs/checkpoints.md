# Saved policies

The repository includes 88 PyTorch files (18.3 MB total). Use the checkpoint for the study you are reproducing. All paths below start at the repository root.

| Files | Count | Purpose |
| --- | ---: | --- |
| [runs/baseline/policy.pt](../runs/baseline/) | 1 | The original healthy four-robot pusher used in the paper. Plain MAPPO fine-tunes it. Contact control and corner handoff keep it frozen. Its [log](../runs/baseline/log.csv) ends at 1.87M of 20M planned steps. The file records no step count. |
| [runs](../runs/) — `db_{open,doorway,corner}_r{4,8}/policy.pt` | 6 | Early single-seed profile in Table 1. The old corner training mix included a layout later removed. Use these weights to replay the profile. |
| [results/matched/train/doorway](../results/matched/train/doorway/) | 45 | Nine methods × five seeds. Includes the learned correction, baselines and imitation controls. |
| [results/matched/train/corner](../results/matched/train/corner/) | 30 | Six methods × five seeds. The eight-robot transfer uses these four-robot weights unchanged. |
| [runs/fault_trained](../runs/fault_trained/) | 1 | Reference policy for the earlier [team-size sweep](../experiments/team_size/sweep.py). |
| [position_study/budget_3m](../position_study/budget_3m/) | 5 | Parent policies for the [teacher experiments](../experiments/demonstrations/README.md), seeds 201–205. |

## Loading the matched models

Use [the replay example](../experiments/extension/README.md#replay-one-mission) to load `results/matched/train/<layout>/<arm>/s<seed>/c64.pt`. The loader checks the layout, method, seed (0–4) and snapshot index. Snapshot 64 is the nominal 16M endpoint. Keep the original pusher alongside the learned modules.

| Arm in the file path | Controller |
| --- | --- |
| `plain`, `mapush`, `residual` | Plain MAPPO, MAPush adaptation, routed residual PPO |
| `res_contact` | Doorway contact rule plus a learned action correction |
| `ours` | Corner handoff |
| `dagger`, `distill` | DAgger with the original teacher or doorway contact teacher |
| `clone`, `clone_contact` | Teacher-only cloning controls |
| `gru` | Recurrent doorway effort control |

The contact rule (`near` or `contact`), fixed rear (`rear`) and scripted turn (`teacher` on the corner) use the base pusher directly. They have no task-specific checkpoint.

## Retraining and continuation

These files support inference. The optimizer, random state, demonstration buffers, later checkpoints and five newly pretrained pushers are absent. Use a separate checkout for [full training](../experiments/extension/README.md#rebuild-the-matched-study) or [independent replication](../experiments/extension/README.md#retrain-doorway-controllers-on-five-pushers). Those commands write to the same paths as the published weights.
