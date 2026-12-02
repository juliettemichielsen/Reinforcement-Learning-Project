# Does a student's recovery depend on its teacher experiencing failures?

Fixed before evaluating checkpoints. Pair five training seeds (201–205). Both teachers start from the same healthy nominal policy. Give each 3M PPO frames, then 480k PPO frames with the same 120k-frame bank of healthy crate-handling demonstrations. In the healthy arm every robot always executes a healthy controller. In the exposed arm the simulator samples the established balanced mixture of healthy teams and one 75-step frozen, random or opposing drive. Exposure includes the usual actor and critic information during teacher PPO. Reuse the existing 3M fault-trained parents. Give neither teacher fault hints when labeling students. Each fresh student starts from the same nominal actor and gets 600k frames of the same balanced fault curriculum, training seeds and optimizer settings. Its deployed inputs are the usual 11 local numbers. On-policy trajectories can differ.

For each seed collect the common bank once using the frozen healthy nominal actor. Use the existing early opposing schedule as a sham sampling tag. When the designated healthy robot first contacts the crate during the first 75 steps, the other three use the existing push demonstrator for the rest of that window. All four drives function, and every demonstration hint is zero. Sharing the bank removes differences in expert action labels between arms. This comparison measures the value of simulated fault experience during teacher PPO when both arms receive ordinary pushing demonstrations. Previous fault-specific demonstrations are a different intervention.

On 400 fresh layouts (two batches of 200, seeds 852407 and 852419), evaluate the teachers with hints off and the local students. Reuse each starting state and first affected robot between conditions. All failures start on action zero. Record delivery within 300 actions for healthy teams, the familiar one-robot 75-step opposing drive, a one-robot 150-step drive, and two simultaneous 75-step drives. The last two schedules never appear in training. The fault script can sometimes assist depending on the robot's starting side. Classify difficulty by observed delivery.

The primary quantity is the reduction in students' healthy-to-fault delivery drop, averaging the two unseen schedules equally. Positive favors the fault-trained teacher. Also report absolute delivery differences in each condition and averaged over the two unseen schedules. A smaller drop accompanied by lower delivery is insufficient to claim better recovery. Summarize paired differences across five training seeds with two-sided 95% Student t intervals (4 df) conditional on this fixed layout bank. Report teacher outcomes separately. Five points is the practical margin for interpreting the primary interval. No checkpoint or condition selection based on outcomes.

## Reproduce locally

Use the project Python environment, original nominal policy and five archived position teachers listed in results/demonstrations/parents.json. Run with one CPU thread per process.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.teacher_exposure.train exposed
python -m experiments.teacher_exposure.train healthy
python -m experiments.teacher_exposure.evaluate
python -m experiments.teacher_exposure.report
```

The per-layout records, training logs and checkpoint hashes belong under position_study/teacher_exposure. Each nominal-to-parent update uses seeds 201–205, continuation updates use 10201–10205, demonstration collection 20201–20205, and student updates 40201–40205.
