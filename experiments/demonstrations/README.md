# Does showing the recovery maneuver improve the learned teacher?

## Fixed design

Each pair starts from the same saved 3M position-aware teacher for that seed (201–205). Both actors see their own observation, fault type and the faulty robot’s side. Restart the critic and Adam for both arms. Keep the previous balanced fault sampler, 75-action duration, 300-action deadline, learning rate 0.0001 and eight PPO epochs.

- Ordinary training gets 600,000 more MAPPO transitions.
- Demonstration training gets 120,000 transitions from a fixed demonstrator and 480,000 MAPPO transitions. The demonstrator follows the starting actor deterministically, except in early opposing faults from first faulty-robot/crate contact through the end of the burst. There the three healthy robots execute the established rear-approach-and-push rule. Charge all 120,000 transitions, including clean episodes and steps outside the maneuver. For each PPO minibatch add mean squared error between the actor’s deterministic two-dimensional action and the demonstrated action on 256 uniformly sampled healthy maneuver examples, at weight 1. No extra actor hints, reward changes or evaluation overrides. Both controllers thus use 3.6M environment transitions including their shared history. They have different counts of PPO updates, as required by the fixed interaction budget.
- Use deterministic CPU execution. Use independent demonstration and fresh PPO streams (offset the parent seed by 20,000 and 10,000 respectively), common PPO seed within each pair. Use final policies only.
- Evaluate on 400 new layouts, each of 731407 and 731417 supplying 200 scenes. Match layouts, victims and random-force streams. Primary endpoint is delivery by action 300 under an early opposing fault. The demonstration teacher must gain at least five percentage points versus ordinary training and have a paired two-sided 95% t interval entirely above zero across the five training seeds. To preserve healthy delivery the lower 95% paired bound on its healthy difference must exceed −2 points. Both criteria are required for a positive paper claim and student work.
- Report frozen, random and late opposing results separately. As a descriptive check of learning, on identical fresh states from the parent’s first-contact maneuver trajectories, compare each final actor’s deterministic push with the demonstrated push. Expert actions are used only for this separate measurement. Script-free delivery is the decision metric.

The layout bank and thresholds were set before training or viewing outcomes.

## Reproduce

The [paper tables](../../results/demonstrations/RESULTS.md) and [compressed episode-level data](../../results/demonstrations/episodes.csv.gz) accompany this protocol. Each row identifies its treatment, training pair, layout, victim, and evaluation condition. For the delivery endpoint use rows with side_hidden equal to zero.

The five 3M parent actors and their configuration files are included under position_study/budget_3m. The recorded experiment used Python 3.12.11 on CPU, torch 2.15.0, torchrl 0.15.0, tensordict 0.15.6 and vmas 1.5.2. Run the following from the repository root.

```sh
python -m unittest -v tests.test_maneuver_demos tests.test_position_teacher
python -m experiments.demonstrations.train ordinary
python -m experiments.demonstrations.train demonstrated
python -m experiments.demonstrations.evaluate
python -m experiments.demonstrations.report
```

Results, the per-episode CSVs and the trained actors are under position_study/demonstrations. The comparison seeds and sample accounting refer to fault-aware fine-tuning after the nominal actor was pretrained.
