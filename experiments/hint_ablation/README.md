# Do explicit teacher fault hints transfer fault-specific recovery?

## Fixed comparison

Reuse five trained local students from the [student study](../students/README.md). Train five paired controls from the same nominal checkpoint, with the same frozen teacher per seed, 600,000 transitions, PPO and imitation updates, architecture, fault sampling, and training seeds. Only when querying the teacher for a target, replace all four type-and-side hint values with the healthy vector (all zero). Both arms experience real faults and use the true fault masks for overriding actions, excluding faulty robots from the loss, and weighting examples. The student has only its own 11 current observations. Each student collects its own trajectories; those can diverge after the first update.

Use 400 new layouts (seeds 831401 and 831419, 200 each) and fixed victim IDs. Create deterministic pairs with identical simulator initialization and state at the switch. Primary test: opposing fault from action 0 through 74 versus healthy. Secondary test: 75 healthy actions from the same nominal policy before switching to each student; fault lasts through action 149. Count deliveries by action 300, including deliveries before a late switch.

- Delivery penalty is healthy delivery minus faulted delivery. The primary contrast is the masked-hint penalty minus the real-hint penalty. A positive lower two-sided 95% paired t bound across five seeds supports a smaller penalty from real hints. Report each arm's net loss, lost and rescued deliveries, and faulted absolute delivery. A smaller penalty alone can reflect a weak healthy baseline.
- Behavior: drive a separate healthy/fault pair using the fixed nominal policy on both branches. Query both local students on exactly the same paired observations, without executing their actions. For the three unaffected robots, measure the Euclidean change in commanded force between branches over the first 20 decisions after the faulty robot first overlaps the crate during the burst (both branches unfinished, stop at fault end). Score per decision, then average seed estimates equally. The primary behavior contrast is real minus masked change for onset 0. A paired interval excluding zero indicates different response magnitude; larger changes alone do not establish better handling. Also report change along the clean crate-to-goal axis and compare the real student's response to zero.
- Crate progress: on the actual student-controlled rollouts, measure distance-to-goal reduction from the switch through the end of the burst, freezing each branch at its first delivery. Compare the fault-induced loss of progress between students as a secondary outcome. Check the unaffected robots' first actions match exactly within each fork. Verify both branches share positions, velocities and observations before the switch. Report evidence for responsiveness and preserved delivery separately.

Use final checkpoints only, deterministic CPU evaluation, and paired seed intervals conditional on the fresh bank. This tests explicit hints when supplying teacher targets; the masked teacher retains its learned weights and can react to the physical scene.

## Reproduce locally

```sh
python -m unittest discover
python -m experiments.students.train masked
python -m experiments.hint_ablation.evaluate
python -m experiments.hint_ablation.report
```

Inputs are the existing verified real-hint students and their original demonstration-trained teachers. Per-layout fork records, paired seed tables, and the report are under position_study/students/hint_ablation.
