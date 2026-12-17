# Attention-MAPPO — project handoff
**Stephanie Samaha | ELEN E6885**

## 1. What I wanted to figure out

The idea was pretty simple: can we make MAPPO learn cooperative transport faster by changing how the centralized critic processes information from the robots?

Rather than changing the controller, I wanted to isolate the critic architecture. The robots still use the same decentralized actor at inference time. I kept the observations, rewards and PPO procedure unchanged within each benchmark, so the comparison is about how the critic processes information during training.

## 2. Where I started

I started with the existing cooperative transport project and Juliëtte's mission database. The task is to get a team of robots to deliver an object while some robots may stop working, behave randomly or act against the team. The database gives us a consistent way to train and evaluate on different fault configurations, noise levels, environments and team sizes.

The full database contains 8,352 missions. I focused the controlled study on the open-floor environment, which has 72 training, 24 development and 48 test missions for each team size. I kept the development and test splits separate.

I created my own branch, `stephanie/attention-mappo`, and kept the original MAPPO implementation intact. The point was to make the new critics optional, so anyone could still run the original model without having to undo my changes.

## 3. What I implemented

I started from the existing MAPPO implementation and built three additional critics, without replacing the original trainer.

| Critic | What it does | Parameters (4 robots) |
|---|---|---:|
| Standard MAPPO | Original centralized MLP | 77,569 |
| Learned attention | Learns how to combine information from different robots | 100,225 |
| Uniform attention | Uses equal attention weights for every robot | 91,905 |
| Matched MLP | Larger MLP with almost the same parameter count as learned attention | 100,255 |

For learned attention, I embed each robot's observation into a 64-dimensional vector, apply four-head self-attention, add a residual connection and layer normalization, average across robots, and pass the result through a value network with two 256-unit hidden layers. The critic produces a shared team value.

The uniform version keeps the aggregation structure but replaces learned attention weights with equal weights. The matched MLP is there to check whether any improvement could simply come from having more parameters.

The important distinction is that the attention mechanism is in the **critic**, not the actor. We don't need attention or centralized observations to execute the trained policy.

## 4. Why I did the ablation this way

Getting a better score with attention is nice, but it doesn't really tell us why the score improved. There are several things changing at once: the number of parameters, the way observations are organized, and the learned attention weights.

So I broke the question into three comparisons:

- Standard vs. learned attention: does changing the critic help at all?
- Learned vs. uniform attention: do we actually need to learn which robots to pay attention to, or is the aggregation structure enough?
- Learned attention vs. matched MLP: could the improvement just come from a bigger network?

The matched MLP has only 30 more parameters than learned attention. Uniform attention keeps the value and output projections, residual connection, normalization and pooling, but replaces the query/key-based weighting with a simple average. It has fewer parameters, so this is not a perfectly parameter-matched isolation of every operation. It is a practical architectural ablation.

I also checked the output shapes, shared team values and attention weights through tests. The full project test suite passed 85 tests. I added dedicated tests for the critic variants, factory and comparison tools.

## 5. How I tested it

I used Juliëtte's mission database and focused on the open-floor environment. All four critics were trained from scratch with four robots and three training seeds (0, 1, 2).

I evaluated on separate development and test missions, including healthy robots and different fault configurations. I also tested the trained actors with eight robots without retraining them.

I first ran a CPU benchmark to check the implementation and see whether the idea was worth pursuing. Then I moved to an NVIDIA L4 GPU to study what happens with a larger training budget.

The CPU and GPU training configurations differ, so I treat them as separate experiments rather than a direct CPU-versus-GPU performance comparison.

## 6. First pass: CPU experiments

Each critic was trained for 200 iterations, with 9,900 frames per iteration (1.98M frames per seed). Across the four architectures and three seeds, that's 23.76M training frames.

I evaluated 24 development missions and 48 test missions per team size, with 20 episodes per mission. The main CPU benchmark contains 28,800 evaluation episodes.

Mean test delivery rate across three seeds:

| Critic | 4 robots | 8 robots, no retraining |
|---|---:|---:|
| Standard | 24.48% | 41.46% |
| Learned attention | 35.69% | 63.09% |
| Uniform attention | 37.22% | 66.70% |
| Matched MLP | 21.22% | 31.91% |

Both attention variants did better than the standard critic at this budget. The larger MLP didn't reproduce that improvement. That was enough motivation to extend the study.

I also built tools for comparing critics, plotting training curves, analyzing healthy and faulty missions, looking at fault activation, and extracting attention weights from individual trajectories. The attention visualization is illustrative; it does not establish that attention reliably identifies faulty robots.

## 7. What I looked at beyond the overall score

The overall delivery rate is useful, but it mixes together very different missions. I wanted to see whether the result was coming from healthy missions, faulty missions or something specific about when a fault actually occurs.

Here are the CPU four-robot test results, averaged across the three training seeds:

| Critic | Healthy missions | Fault-configured missions | Success when fault starts |
|---|---:|---:|---:|
| Standard | 29.17% | 24.05% | 31.99% |
| Learned attention | 40.00% | 35.30% | 43.90% |
| Uniform attention | 43.75% | 36.63% | 45.16% |
| Matched MLP | 25.42% | 20.83% | 27.57% |

The last column is conditional on the fault actually starting. I calculate it using the number of fault-started episodes, rather than giving every mission the same weight regardless of how many faults were activated. This matters because a progress-triggered fault might never start if the robots don't make enough progress.

I also looked at the paired healthy-twin fault cost. The four-robot CPU test mean costs were 5.11, 4.70, 7.12 and 4.58 percentage points for standard, learned attention, uniform attention and matched MLP respectively. So the better delivery rate does not automatically mean the model is less affected by faults. Uniform attention, for example, has the highest overall delivery rate in this CPU test but not the lowest fault cost.

I added statistical comparison tools, including paired bootstrap confidence interval estimation, and fixed the bootstrap implementation. For the main reported comparisons I use the mean and sample standard deviation across training seeds, not a claim of statistical significance.

### Looking inside attention

I built tools to extract the attention matrices from a rollout and plot them before and during a fault. One example uses a frozen robot triggered at 50% progress. The fault started at step 270 and the episode ended at step 300, without a successful delivery. There were only 30 observed fault-active steps and no recovery window.

The extracted tensor has shape `(300, 4, 4, 4)` — time, attention heads, query robots and key robots. The mean attention mass on the faulty robot was about 26.9%, compared with 25% for uniform weighting. That's a small difference in one trajectory, not evidence of a reliable fault detector. I kept the plots because they make it possible to inspect what the network is doing rather than treating attention as a black box.

## 8. Generalization: what happens with more robots?

I trained with four robots and then evaluated the same actors with eight. No fine-tuning, no new training and no transfer of the centralized critic into the execution loop. The actor is decentralized, so the same policy can be applied to each robot in the larger team.

At the CPU budget, learned attention went from 35.69% with four robots to 63.09% with eight. Uniform attention went from 37.22% to 66.70%. Standard MAPPO reached 41.46% with eight robots and the matched MLP reached 31.91%.

Compared with the standard critic, learned attention gained 21.63 percentage points on the eight-robot test and uniform attention gained 25.24 points. Those are comparisons within the CPU protocol, not against someone else's trained controller.

I also started exploring doorway and corner environments. Those runs were incomplete across architectures and seeds, so I stopped that sweep and did not include it in the final benchmark. The completed generalization study is about team size in the open-floor environment, not generalization to unseen geometry. I did not retrain a GRU baseline; the branch includes comparison tooling, but not a completed new GRU experiment.

## 9. Extended GPU experiments

I added checkpoint-based training and evaluation scripts so I could compare the critics at the same number of environment frames rather than just looking at one final checkpoint.

The GPU setup collects 79,200 frames per iteration. I used two common test budgets:

- Iteration 32: 2,534,400 frames per seed.
- Iteration 88: 6,969,600 frames per seed.

The common final budget represents 83,635,200 training frames across the 12 model/seed combinations. Some runs went beyond that, but I excluded those later checkpoints from the final comparison.

For the development curves, I used six shared checkpoints: 16, 32, 48, 64, 80 and 88. That's 72 evaluations (34,560 episodes). For the test benchmark, I used 48 missions, 20 episodes per mission, four critics, three seeds, two team sizes and two training budgets: 46,080 episodes in total.

The GPU evaluations were run without healthy-twin rollouts. I therefore don't use them to make paired fault-cost claims.

### How I handled the longer runs

I added a checkpoint-based trainer, evaluator and launcher instead of repeatedly starting training from scratch. The training state saves the model, optimizer, iteration, frame count and random-number-generator states, so runs can resume. The launcher evaluates saved policies at selected checkpoints and records development scores.

The GPU configuration uses 264 parallel environments, 300 steps per episode, 20 PPO epochs, a learning rate of 0.0001, gamma 0.99, GAE lambda 0.9 and PPO clipping of 0.2. The CPU benchmark uses 33 parallel environments and 9,900 frames per iteration. The larger GPU batch changes the training setup, which is why I don't interpret the CPU-to-GPU score difference as a hardware effect.

I stopped the extended runs once the common 88-iteration comparison was available. I then filled in the missing standard-MAPPO development checkpoints and evaluated all four architectures at the same six checkpoints. This avoids comparing one model's best or latest checkpoint against another model that trained for fewer frames.

## 10. What came out of it

### Four-robot test results

Mean delivery rate ± sample standard deviation across the three training seeds:

| Critic | 2.53M frames | 6.97M frames |
|---|---:|---:|
| Standard | 57.29 ± 3.96% | 72.36 ± 2.11% |
| Learned attention | 66.35 ± 2.33% | 74.41 ± 0.68% |
| Uniform attention | 65.94 ± 2.88% | 74.41 ± 0.74% |
| Matched MLP | 60.24 ± 3.67% | 72.78 ± 1.31% |

### Eight-robot test results (zero-shot)

| Critic | 2.53M frames | 6.97M frames |
|---|---:|---:|
| Standard | 93.44 ± 0.21% | 95.76 ± 0.32% |
| Learned attention | 94.69 ± 0.55% | 96.18 ± 0.32% |
| Uniform attention | 94.41 ± 0.32% | 95.94 ± 0.28% |
| Matched MLP | 90.49 ± 3.31% | 96.04 ± 0.28% |

### How learning progresses

Mean development delivery rates (%):

| Frames (M) | Standard | Learned attention | Uniform attention | Matched MLP |
|---:|---:|---:|---:|---:|
| 1.27 | 12.57 | 29.17 | 28.68 | 10.56 |
| 2.53 | 64.24 | 71.11 | 70.14 | 64.38 |
| 3.80 | 70.76 | 74.51 | 74.72 | 71.04 |
| 5.07 | 75.49 | 76.94 | 75.35 | 73.33 |
| 6.34 | 77.29 | 77.99 | 78.19 | 75.07 |
| 6.97 | 77.50 | 78.33 | 78.06 | 76.67 |

## 11. How I interpret the results

The most interesting part is not that attention gets a slightly higher final score. It's that it gets to a good score earlier.

At 2.53M frames, learned attention is 9.06 percentage points ahead of standard MAPPO on the four-robot test set. At 6.97M frames, that gap is only 2.05 points. The development curves tell the same general story.

Uniform attention is almost identical to learned attention. That suggests the way we aggregate robot observations may be more important than learning individual attention weights in this particular setting. The matched MLP helps control for parameter count, and it doesn't reproduce the early attention advantage.

For eight robots, all four trained actors transfer without retraining and reach over 95% delivery at the larger budget. That's a useful transfer result, but it doesn't show that attention is uniquely better at generalization. Having more robots may also make this task easier.

So my takeaway is that structured critic aggregation appears to improve sample efficiency here. I wouldn't claim that learned attention is necessary, that it improves fault robustness specifically, or that it achieves a better asymptotic solution. We only tested three seeds in the open-floor environment.

This is an independent architecture study, not a head-to-head comparison with the controllers in the main paper. The protocols and training budgets are different.

## 12. Where everything lives

Branch: [stephanie/attention-mappo](https://github.com/juliettemichielsen/Reinforcement-Learning-Project/tree/stephanie/attention-mappo)

| Path | What's inside |
|---|---|
| `transport/attention_critic.py` | Learned attention critic |
| `transport/critic_factory.py` | Experimental critic selection |
| `experiments/database/train_attention.py` | CPU benchmark trainer |
| `experiments/database/train_convergence.py` | Checkpoint-based training |
| `experiments/database/run_convergence.py` | Checkpoint evaluation |
| `experiments/database/launch_convergence.py` | Extended training launcher |
| `analysis/` | Comparison, plotting and statistical analysis tools |
| `results/attention_analysis/final/` | Final CPU tables, figures and numerical results |
| `results/gpu_attention_final/` | Staged GPU results, raw evaluation CSVs and analysis |
| `scripts/gpu_attention/` | GPU evaluation scripts staged for the final commit |

The GPU analysis folder contains `01_learning_curves.pdf`, `02_architecture_ablation.pdf` and `03_team_size_transfer.pdf`, plus PNG versions and CSV tables.

To regenerate the GPU figures from the original extracted archive, run `python analyze_final_gpu.py` from the archive's extracted root, using an environment with NumPy, pandas and matplotlib. For the reorganized repository version, the script's ROOT must point to its own directory (`Path(__file__).resolve().parent`). No training is required to regenerate these figures.

## 13. How to reproduce the work

If you just want to see the results, start with `results/attention_analysis/final/` for CPU and `results/gpu_attention_final/final_analysis/` for GPU (once the final GPU push is confirmed). You don't need to train anything.

For the CPU experiment, an example training command from the repository root is:

```bash
python -m experiments.database.train_attention \
  --env open --robots 4 --critic_type attention \
  --run_name attention_open_r4_s0 --init_actor none \
  --n_iters 200 --frames_per_round 9900 --device cpu --seed 0
```

Repeat with `standard`, `uniform` and `matched_mlp` and seeds 0, 1 and 2 to reproduce the comparison. To evaluate a saved actor:

```bash
python -m experiments.database.run \
  --who attention_open_r4_s0 --split test --env open \
  --robots 4 --episodes 20 --device cpu \
  --out results/test_evaluation/attention_open_r4_s0
```

Use `--robots 8` and a different output directory for the team-size transfer experiment. For GPU, the checkpoint-based scripts are in `experiments/database/` and the evaluation shell scripts are in `scripts/gpu_attention/`. These scripts were written for the original VM layout; review paths and checkpoint availability before rerunning them. The large policy and optimizer checkpoints are in the local archive, not the final Git commit.

Other useful files in the branch include `analysis/compare_critics.py`, `analysis/statistical_analysis.py`, `analysis/generalization_analysis.py`, `analysis/fault_analysis.py`, `analysis/collect_attention.py`, `analysis/plot_attention.py` and `analysis/plot_learning_curves.py`. The CPU final folder also contains the healthy-versus-faulty plots, fault-cost plots, seed variability, training reward, attention heatmaps and LaTeX tables. The GPU figures focus on learning speed, architectural ablation and team-size transfer.

## 14. Validation and current status

- The CPU implementation passed the project test suite (85 tests).
- All 72 common GPU development evaluations passed checks for mission IDs, episode counts, environment, team size and valid delivery rates.
- All 48 GPU test evaluations were independently aggregated from mission-level CSVs. The means and standard deviations matched the saved summaries.
- The 188 MB GPU archive was downloaded, gzip-checked and SHA-256 verified before the VM was stopped.
- CPU work has been pushed to the branch. GPU work is complete and staged locally; the final remote push has not yet been confirmed at the time of writing.
- Large checkpoints, intermediate smoke tests and unfinished spatial experiments are deliberately excluded from the final GitHub commit. The full GPU archive is backed up locally.
