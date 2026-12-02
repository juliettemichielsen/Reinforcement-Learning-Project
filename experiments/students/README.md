# Can a local student learn the recovery teacher’s actions?

## Comparison fixed before training

Start both shared actors from the same nominal local policy in runs/baseline/policy.pt. Each robot gets 11 current values describing its own position and velocity, crate position relative to itself and the goal, crate velocity, and the on-goal flag. Each robot acts independently. Use the same feedforward actor, centralized critic using the robots’ observations and focal identity, healthy-action mask, balanced fault schedule, reward, optimizer, and 600,000 new environment transitions for both arms. Training uses five matched seeds (40201–40205), 60 batches of 10,000 transitions, eight PPO epochs and learning rate 0.0001. No teacher initialization or scripted actions.

- Direct training uses MAPPO.
- The student also uses MAPPO. Its paired frozen demonstration-trained teacher supplies a target force for each state visited by the student. The teacher sees the fault type and side during labeling. Only the student’s actions enter the simulator. Add a weight-one mean squared force loss, averaging healthy robot examples during active opposing faults and other healthy decisions as two equally weighted groups when both occur. Both arms take the same number of optimizer steps. Labeling adds compute and reuses an existing teacher trained on 3.6M fault-aware transitions after nominal pretraining.
- On fresh layout seeds 811307 and 811319 (200 layouts each), score standalone student, direct and teacher on the same seven fault/onset conditions and affected robots. Primary outcome is delivery within 300 actions with an opposing fault during actions 0–74. Report paired seed differences and two-sided 95% t intervals. Use the previous meaningful-gain rule for student versus direct (at least +5 points and lower bound above zero) and healthy guardrail (lower bound above −2 points). Separately call the student within five points of teacher primary delivery only if the lower bound on student minus teacher exceeds −5.
- To check the behavior itself, replay the trained teacher’s early opposing trajectories and query both local actors on the same observations. Score the three healthy robots starting at the first faulty-robot/crate contact until the burst ends or delivery. Report mean squared error per action component. Count evidence of closer imitation if the paired interval for direct error minus student error is above zero. These queries do not influence any delivery scores. Report whichever outcomes occur; behavior agreement and delivery are distinct questions.

## Reproduce locally

Use the same Python 3.12 CPU environment and five final demonstration teachers from the [demonstrations experiment](../demonstrations/README.md). The training commands can run concurrently.

```sh
python -m unittest discover
python -m experiments.students.train direct
python -m experiments.students.train student
python -m experiments.students.evaluate
python -m experiments.students.report
```

Each evaluation directory under position_study/students contains the complete per-scene results and the matched action measurements. The results directory contains the paired tables, decisions and hashes. The scripts never publish results.
