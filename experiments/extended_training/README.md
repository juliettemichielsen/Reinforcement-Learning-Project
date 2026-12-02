# Does more training improve fault recovery?

## Why extend training?

On 400 held-out layouts, students of fault-trained teachers delivered 2.25 percentage points more often across the two harder fault schedules. They also delivered 1.00 point more often on healthy teams. The estimated reduction in the drop caused by switching on the fault was 1.25 points (95% interval −0.41 to +2.91). The teachers' corresponding reduction was 1.40 points (+0.73 to +2.07).

Timing matters. With one opposing drive lasting 150 actions, students of fault-trained teachers delivered 29.10% of crates by action 250 and 46.20% by action 300. The last 50 actions accounted for 17.10 percentage points of delivery. The attached 900-action replay covered an earlier demonstration study. First establish how often the current checkpoints deliver late and how much extra time the fault costs on the same layout.

## 1. Measure the current policies

Replay all 20 saved exposure-study policies on the existing 400 layouts for 900 actions. Verify every first delivery through action 300 against the archived record. For each rollout record the first delivery action, assigning 900 to an unfinished run for the capped-time average. Separately report the fraction unfinished at 900 and delivery by actions 300 and 600. A time cap keeps the hardest layouts in the analysis. This phase uses zero training frames.

## 2. Build one stronger starting policy

Train the healthy nominal policy from scratch for 20M simulator frames with the original healthy task, optimizer settings and 300-action training deadline. Its previous log ends at 1.87M of the configured 20M. The saved file contains actor weights only. A fresh, deterministic CPU run lets us measure a single uninterrupted learning curve. Record checkpoints at 1.87M, 5M, 10M, 15M and 20M. Compare them on fixed development layouts and use the 20M checkpoint for every downstream arm. Include the archived nominal as a reference. Report the 15M-to-20M change and its uncertainty across layouts. A fixed budget alone cannot establish convergence. All downstream conclusions are conditional on this shared starting policy.

## 3. Give paired teachers more practice

Use five paired training seeds, 201–205. For each seed build one healthy-only teacher and one teacher that experiences the original balanced mixture of healthy, frozen, random-drive and opposing-drive episodes. Initialize both from the same 20M nominal. Keep the existing architecture, reward, drive overrides, fault hints during teacher training and optimizer settings. Create one 120k-frame healthy pushing demonstration bank per seed with the new nominal and give the identical bank to both teachers.

Each teacher gets 3M PPO frames followed by 3.48M PPO frames with imitation from its fixed bank. Save the actor 480k frames into imitation and again at the end. Including the shared demonstration collection, these are 3.6M and 6.6M frames per teacher. Take both checkpoints from one continuous imitation phase, with the same optimizer and critic throughout that phase. The paired short and long checkpoints isolate additional teacher practice on the stronger starting policy. Evaluate both teachers with their hints off, as when they advise students.

## 4. Test what transfers to a local student

For each seed train four students, one for each combination of teacher exposure (healthy-only or fault-trained) and teacher budget (3.6M or 6.6M). Add one direct-MAPPO control per seed. All five start from the same 20M nominal, see the same balanced fault distribution and get the same number of PPO updates. Each student acts from the same 11 local values. Its frozen teacher labels the student's own states with its fault hints off. Save each run at 600k and 1.2M student frames.

The four tutored arms identify whether extra teacher practice increases the benefit of seeing faults during teacher training. Reading both student checkpoints separately identifies the benefit of additional student practice. The direct control measures what those same observations and training frames achieve without teacher advice.

## What counts as recovery?

Before training, freeze seeds and manifests for separate development and final test banks. Use two fresh batches of 200 layouts each for final testing with the same layouts and affected robots across arms. Keep the familiar one-robot 75-action fault as a reference. Reserve the one-robot 150-action fault and simultaneous two-robot 75-action faults for evaluation. Both start at action zero and receive equal weight. Keep the original fault sampler, script and demonstration procedure through this experiment. Increasing fault frequency, adding hard schedules to training or refreshing the demonstrations would answer separate questions.

The primary student comparison uses the 6.6M teachers and the 1.2M students. For each policy and layout, subtract healthy capped delivery time from faulted capped delivery time. Compare that delay between students of healthy-only and fault-trained teachers. Positive steps saved favor fault exposure. Report the two individual fault schedules, absolute healthy and faulted times, 300-action delivery and 900-action non-delivery alongside this estimate. Average within each training seed first, then report paired differences and two-sided 95% t intervals across the five seeds, conditional on the fixed final bank.

A lower interval bound above zero for steps saved and faster absolute delivery under faults support a recovery benefit. Report the magnitude in simulator actions. Retain the earlier five-percentage-point benchmark separately for delivery at 300 actions. To attribute a larger transfer benefit to additional teacher training, also compare the fault-exposure advantage at 6.6M versus 3.6M teacher frames with the student budget fixed at 1.2M. An interval spanning zero leaves the increase uncertain. Compare 600k and 1.2M students of the identical teacher to diagnose student undertraining. If teachers improve on clean and faulted teams by similar amounts, describe the improvement as faster crate handling.

## Cost and deliverables

| Work | Independent trajectories | New simulator frames |
|---|---:|---:|
| Healthy nominal | 1 | 20.0M |
| Teacher PPO, including the imitation phase | 10 | 64.8M |
| Shared demonstration collection | 5 banks | 0.6M |
| Four tutored students and one direct arm per seed | 25 | 30.0M |
| **Total** | | **115.4M** |

The old nominal log implies about seven worker-minutes per million frames. Recent local training logs give roughly five for teacher pretraining, six for teacher imitation and seven for student training. Budget about 12 single-worker training hours in total, or roughly 7–9 elapsed hours with two workers after the shared nominal finishes. Evaluation and implementation are additional. The 900-action replay and the nominal learning curve are the first deliverables. Save subsequent per-layout delivery times, paired seed tables, learning curves, configuration files and checkpoint hashes locally. Deterministic replay and fixed checkpoints allow either outcome to be reported.

## Reproduce the extended run

Run from the repository root on a CPU with the project dependencies installed. The final test uses layout seeds 877103 and 877121, with 200 layouts per seed. The baseline development layouts use seeds 863101 and 863119.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
python -m transport.train --device cpu --p_fault 0 --seed 0 --deterministic --n_iters 2000 \
  --checkpoint_iters 187 500 1000 1500 2000 \
  --run_name "$PWD/position_study/extended_training/nominal_20m_s0"
python -m experiments.extended_training.train healthy
python -m experiments.extended_training.train exposed
python -m experiments.extended_training.evaluate healthy
python -m experiments.extended_training.evaluate exposed
python -m experiments.extended_training.report
```

Both teacher arms and all students share the final nominal checkpoint. One instance of each arm can train concurrently. [Final results and instructions for checking the tables without retraining](../../results/extended_training/RESULTS.md)
