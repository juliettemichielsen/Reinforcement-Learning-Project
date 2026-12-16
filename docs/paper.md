# Reproduce the paper

Run commands from the repository root. Choose the level of reproduction you need.

| Goal | Requirements | Start here |
| --- | --- | --- |
| Recalculate the four tables and Figure 2a | Python 3.12, standard library | [Published scores](#published-scores) |
| Recalculate the allocation interval | Python and NumPy | [Paired allocation](#paired-allocation) |
| Watch how the policies score on the same starts | [CPU environment](../experiments/extension/README.md#set-up-the-cpu-environment) and [included weights](checkpoints.md) | [Replay and evaluation](#replay-and-evaluation) |
| Train policies and generate new scores | Separate checkout, CPU workers and several GB of disk space | [Training](#training) |

## Published scores

```sh
python3 -m experiments.paper
python3 -m experiments.extension.verify
```

The [first command](../experiments/paper.py) prints the paper values. The [second](../experiments/extension/verify.py) checks paired counts, later training budgets, stopping decisions and supplementary studies. Keep Python assertions enabled. Both commands read committed CSVs and leave the checkout unchanged.

In the output, O, D and C denote open floor, doorway and corner. The digit gives the team size. The [controller key](checkpoints.md#loading-the-matched-models) maps each method to its name in the files.

| Paper location | Input and calculation |
| --- | --- |
| Table 1 · early MAPPO | [Counts by schedule](../results/paper/profile_and_rear.csv), arm `plain`. Pool 50 starts per test mission for each layout and team size. One training seed per setting, about 2M steps. |
| Table 2 · matched comparison | [Doorway and four-robot corner](../results/matched/tables/seeds.csv), [corner transfer](../results/extension/tables/transfer_seeds.csv) and [fixed rear](../results/paper/profile_and_rear.csv), arm `rear`. The eight-robot handoff and routed residual cells use the [same-machine paired evaluation](../results/extension/tables/corner8_paired_seeds.csv). |
| Figure 2a · gain over MAPPO | Subtract plain MAPPO within each seed using the original matched and transfer scores. Report the mean and paired 95% Student t interval across five differences. The eight-robot handoff gain is +12.48 percentage points. |
| Figure 2b · selected trajectory | [Crate paths and scene](../results/paper/replay.json), seed 0, attempt index 25. Across [24,000 paired starts](../results/paper/opposition.csv), contact residual alone delivered 7,301 times and plain MAPPO alone delivered 1,114 times. The pictured trajectory is one example. |
| Table A1 · activation | Use the same original scores as Figure 2a. Each cell gives delivery over all scheduled attempts. After a slash, the second value gives the percentage on which every assigned fault activated. |
| Appendix B · training | [Rate search](../results/matched/tables/search.csv), [scheduled work and updates](../results/extension/tables/work.csv) and [stopping decisions](results.md#how-far-did-training-progress). |
| Table C1 · independent replication | [Counts by pusher](../results/extension/tables/contact_pusher_counts.csv) and [paired differences](../results/extension/tables/contact_pusher_paired.csv). Average across five pretrained pushers with downstream seed 0. The test difference is +1.19 points, with a 95% interval of −7.54 to +9.92. |

**Denominators.** Table 2 uses 100 starts per mission. The eight-robot doorway has 528 test missions and each corner has 704. “All” includes healthy missions and faults that never activated. “Opposed” selects permanent opposition by the nearest robot from step zero. The 48 doorway and 64 corner held-out missions per setting are separate. The team inspected these schedules during development, so the comparisons are exploratory.

**Uncertainty.** Table 2 reports the sample standard deviation across five training seeds (0–4) sharing a single pretrained pusher. Fixed controllers have one score. Table C1 instead varies pretraining seeds 7101–7105. A gain in the first comparison need not persist in the second.

## Paired allocation

With [NumPy installed](../requirements.txt), add the Appendix C bootstrap to the table command.

```sh
python3 -m experiments.paper --allocation
```

We apply the same unboosted controller for 110 steps, then assign extra effort to nearby rear robots or rotate the boosts among nearby robots. Keep starts where the fault activated and use those same starts for healthy twins. For each [reset batch](../results/paper/allocation.csv), subtract the healthy gain from the opposed gain.

The original pusher gained 178 opposed and 26 healthy deliveries in 5,969 pairs. That reduced the opposition penalty by 2.55 points (95% interval 1.94 to 3.18). The bootstrap resamples 30 paired batches per layout family 10,000 times with seed 51271. The five new pushers on shifted layouts tied at 14,792 opposed deliveries in 29,857 attempts. This allocation effect did not replicate.

## Replay and evaluation

After [CPU setup](../experiments/extension/README.md#set-up-the-cpu-environment), run the [one-mission comparison](../experiments/extension/README.md#replay-one-mission). The development example returns 68/100 for plain MAPPO and 76/100 for contact residual on the reference Mac.

To rescore one early policy from Table 1, run the following example. Remove `--limit 1` for all test missions. Change both the policy name and the environment or team size for another setting.

```sh
python -m experiments.database.run --who db_doorway_r8 --env doorway --robots 8 \
    --split test --episodes 50 --limit 1 --out results/replay/doorway_r8
```

Use [paired corner evaluation](../experiments/extension/README.md#compare-eight-robot-corner-policies) for the eight-robot comparison without training. For a fresh fixed-rear evaluation, run `python -m experiments.after_fault.benchmark --arm rear --workers 2` in a separate checkout. This writes `results/after_fault/rear.jsonl`.

The archived fixed-rear run in Table 2 delivered 49,386/52,800 overall and 3,967/4,800 under opposition. Its counts come from the original per-mission evaluation (`after_fault/individual/official_rows.csv` in the research archive). A separate local replay delivered 49,467 and 3,977. The committed schedule counts preserve the paper run. Use one platform for paired comparisons.

## Training

Full training writes to the published checkpoint and result paths. Keep a reference checkout and train in a second one. The repository provides inference weights and compact evidence. It omits raw episode archives and optimizer states.

1. Follow [matched training](../experiments/matched/README.md#reproduce-the-study) for the 16M run, learning-rate search and fixed controls. The [method notes](../experiments/matched/README.md#which-methods-are-comparable) describe the VMAS adaptations. The budget includes demonstrations. It does not equalize active steps, teacher queries or computation.
2. For [transfer and longer runs](../experiments/extension/README.md#rebuild-the-matched-study), keep the same training workspace. If the matched run already finished, start at `experiments.extension.continue_fit`. The 24M results and subsequent plateau checks are follow-ups.
3. For [Table C1](../experiments/extension/README.md#retrain-doorway-controllers-on-five-pushers), train five new open-floor pushers for 20M steps each. For each pusher, train both methods for 15,998,400 scheduled steps. The four-controller evaluation covers 1,152,000 episodes including held-out missions.
4. The [effort selector](../experiments/extension/README.md#train-five-independent-pushers-and-recovery-controllers) uses a larger training budget. Its 74.44% versus 58.50% comparison is separate from Table C1.

For earlier teacher studies and other diagnostics, see the [experiment index](../experiments/README.md).
