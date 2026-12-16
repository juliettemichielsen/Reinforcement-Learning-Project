# Reproduce the transport studies

Run all commands from the repository root. [Read the results](../../docs/results.md) or [inspect the protocol](PROTOCOL.md).

| Goal | Inputs | Where to start |
| --- | --- | --- |
| Check the reported numbers | Committed CSVs and Python 3.12 | [Verify the tables](#verify-the-tables) |
| Compare doorway methods across starting policies | Five open-floor pushers and CPU dependencies | [Retrain the controllers](#retrain-doorway-controllers-on-five-pushers) |
| Compare handoff and routed residual PPO with eight robots | Included 16M weights and CPU dependencies | [Run the paired corner evaluation](#compare-eight-robot-corner-policies) |
| Run a trained controller | Included 16M weights and CPU dependencies | [Replay one mission](#replay-one-mission) |
| Check the training code | CPU dependencies and a few minutes | [Run small checks](#run-small-checks) |
| Repeat the full studies | A separate checkout, support for `fork` and space for several GB of outputs | [Rebuild the matched study](#rebuild-the-matched-study) |

## Verify the tables

For Tables 1, 2, A1 and C1, run `python -m experiments.paper`. See the [paper guide](../../docs/paper.md) for the exact inputs and protocols. For the follow-up studies, run the command below.

```sh
python -m experiments.extension.verify
```

This command checks the committed CSVs without running the simulator. Expect 92.781061 for `res_contact` at 24M and 60.087121 for `plain` with the original pusher. At 16M on five independent pushers, contact residual beats plain MAPPO on three test comparisons and four held-out comparisons. The separate ungated effort controller improves on fixed rear for all five pushers on both splits.

## Set up the CPU environment

The paper tables need only Python 3.12. For the simulator and figures, create a virtual environment at the repository root. The fast collector depends on the physics implementation in VMAS 1.5.2.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Apple silicon, use `python -m pip install -r requirements-macos.txt` in the install step to reproduce the [full Python 3.12.11 environment](../../requirements-macos.txt) used for the local replication. It includes the [six direct dependencies](../../requirements.txt). For CPU-only Linux, install the CPU build of torch 2.15.0 before the requirements. The original comparison used Python 3.12.3 and torch 2.15.0+cpu on Linux.

Use the same platform for both sides of a paired replay. Floating-point differences can change a trajectory. Leave Python assertions enabled.

## Compare eight-robot corner policies

Run both methods together from the included four-robot checkpoints. This needs no training or external score files.

```sh
python -m experiments.extension.corner_transfer --workers 2
```

Adjust `--workers` to fit available memory and CPU cores. Each worker uses one PyTorch thread. The command pairs five training seeds on the same 100 starts for each of 704 test and 64 held-out missions. It checks checkpoint hashes, starting positions and the robot affected by each immediate single fault.

Find the summary in `results/extension/paired/corner8_paired.csv` and outcome counts in `corner8_paired_seeds.csv` in the same directory. Compare them with the [published summary](../../results/extension/tables/corner8_paired.csv) and [seed counts](../../results/extension/tables/corner8_paired_seeds.csv). The test `all` row reports 98.01% handoff and 96.79% routed residual PPO. The difference uses the unrounded scores. Fault groups overlap, so do not add them together.

## Replay one mission

This example loads two seed-0 checkpoints at 16M. Both policies face the same 100 starts on a development mission with an opposing robot from step zero.

```sh
python - <<'PY'
from experiments.longrun import score
from experiments.longrun.recovery import OPP
from experiments.matched.run import load

score.init()
row = next(r for r in score.panel("doorway") if r["faults"] == OPP)
for arm in ("plain", "res_contact"):
    model = load("doorway", arm, 0, 64)
    result = score.episode(row, arm, 0, 64, 100, loaded=model)
    print(arm, result["delivered"], "of", result["episodes"])
PY
```

The reference replay returned 68 of 100 for plain MAPPO and 76 of 100 for contact residual. This is one development row. The headline percentages average different checkpoints over the full test set.

## Run small checks

```sh
python -m unittest discover
python -m experiments.extension.budget ours 0 32000 --smoke --evaluate
python -m experiments.extension.pushers 7101 --smoke --spatial
python -m experiments.extension.selective --smoke --workers 2
python -m experiments.extension.official --smoke --workers 2
```

Two tests use optional local archives. A clean checkout skips the old frozen selector replay and the mission-level corner archive check. The small supervision fit uses 160 retained examples. The pusher check uses 3,000 frames. The last two commands fit and evaluate controllers on the included baseline with separate smoke data. Check `results/selective/smoke/baseline/dev_check/summary.csv` for eight development batches.

Rebuild the figures from the committed tables without training.

```sh
python -m experiments.extension.figure
python -m experiments.after_fault.figure
python -m experiments.passage.figure
```

## Rebuild the matched study

**Use a separate checkout for full runs.** Training writes to tracked checkpoint paths and analysis rewrites tables. Keep the reference checkout for comparison. Start in the new checkout with the CPU environment above. The parallel training queues use the `fork` start method. Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1. The worker counts below are examples. Keep at least one worker available for scoring.

The repository includes the [selected learning rates](../../results/matched/chosen), [16M inference weights](../../results/matched/train), [original pusher](../../runs/baseline) and [mission manifest](../../results/database/manifest.csv). Inference weights omit optimizer state, random state and demonstration buffers. Start with the matched training run to rebuild them. The optional search repeats three rate trials with seeds 100 and 101. Skip it to reuse the published rates.

```sh
# Optional rate selection
python -m experiments.matched.search --workers 6

# Train and score 16M, validate the 30 continuation states, then extend them.
python -m experiments.matched.run --workers 6
python -m experiments.extension.continue_fit
python -m experiments.extension.queue --workers 6 --learners 4
python -m experiments.extension.report
```

The queue reuses four-robot corner scores and evaluates the same 16M policies at eight robots. It continues 30 fits through 20M and 24M. The [tables](../../results/extension/tables) include transfer by seed, paired contrasts, scheduled work and stability checks. Checkpoints 64, 80 and 96 correspond to nominal 16M, 20M and 24M. The extension report reads the raw 16M and later scores from this run. It checks each checkpoint hash. To rebuild the earlier figures and comparisons with scripted controls, follow the [matched report procedure](../matched/README.md#reproduce-the-study).

### Continue the three unresolved baselines

Keep a complete copy of the 24M workspace, including untracked optimizer states. In a separate copy of that workspace, run the following commands once the extension report has finished.

```sh
touch results/extension/continuation-only
python -m experiments.extension.plateau preflight
for arm in plain mapush residual
do
    python -m experiments.extension.plateau "$arm" --workers 6 --seconds 14400 --max-m 36
done
python -m experiments.extension.convergence
```

The four-hour limit per invocation is an example. Check `results/extension/plateau/<arm>/status.json`. If it says `budget_pause`, rerun that arm with another time allowance. The queue resumes saved progress. Run preflight only on the original 24M states. Wait for a completed milestone from each method before rebuilding the table. The 36M cap ends a run even if stability remains unresolved. See [the two stopping rules](PROTOCOL.md).

## Compare supervision budgets

This independent study uses the included rates. The parallel runner trains and scores three methods with three label caps and five seeds. It validates the scheduled steps, teacher queries, development checkpoints and two endpoint splits before writing [efficiency.csv](../../results/supervision/efficiency.csv).

```sh
python -m experiments.extension.supervision --workers 6
```

Use at least three workers. To repeat one cell, run `python -m experiments.extension.budget ours 0 32000 --evaluate` in a separate checkout. Choose `ours`, `dagger` or `clone`, seed 0 through 4, and a cap of 32000, 128000 or 512000. The cap counts retained examples.

## Retrain doorway controllers on five pushers

Use the [CPU environment](#set-up-the-cpu-environment). Skip the loop if you already have the five verified `runs/extension_open_<seed>` directories from the recovery study.

```sh
for seed in 7101 7102 7103 7104 7105
do
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python -m experiments.extension.pushers "$seed"
done
python -m experiments.extension.contact_pushers --workers 2
```

The command fits contact residual PPO and plain MAPPO for 15,998,400 scheduled steps each per pusher. It reuses the selected actor learning rates of `1e-4` and `5e-5`, respectively, with downstream seed 0. The residual corrects the frozen contact controller. Plain MAPPO fine-tunes the pusher. Each worker runs one pusher at a time and scores both learned methods, fixed contact and fixed rear on 100 starts per mission.

Rerun the last command to resume. Each pusher has its own directory under `results/extension/contact_pushers/`. Compare the two CSVs there with the [published counts](../../results/extension/tables/contact_pusher_counts.csv) and [paired differences](../../results/extension/tables/contact_pusher_paired.csv). The counts give deliveries per method out of `attempts`. The 528 test missions include overlapping fault groups. The 48 held-out missions are separate. Each interval uses the five within-pusher differences.

## Train five independent pushers and recovery controllers

This study starts each pusher from scratch. Each seed gets its own controller. Train the pushers with three CPU threads each, then use one thread per evaluation worker. Keep the independent actors together for the paired analysis.

```sh
for seed in 7101 7102 7103 7104 7105
do
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python -m experiments.extension.pushers "$seed" --spatial
    python -m experiments.extension.selective --actor "extension_open_$seed" --workers 6
done
python -m experiments.extension.evidence pilot
for seed in 7101 7102 7103 7104 7105
do
    python -m experiments.extension.official --actor "extension_open_$seed" --workers 6
done
python -m experiments.extension.replication
```

Each pusher must finish 20M frames. If pretraining stops before `verified.json` exists, preserve the incomplete directory separately before starting that actor again. Pilot data live under `results/selective/full/<actor>`. Each official run scores eight controllers over 528 test and 48 held-out missions. The replication report checks the actor fingerprints and all 300 paired reset batches. It writes [per-pusher results](../../results/recovery/by_pusher.csv), [means](../../results/recovery/benchmark.csv) and [spatial controls](../../results/recovery/spatial.csv). The pilot command writes `pilot_contrasts.csv` and `pilot_by_pusher.csv` in `results/selective/full`. The published copies live in [results/recovery](../../results/recovery). Leave the confirmation panel reserved.

## Reproduce the two diagnostic panels

### Opposition after a common history

Use the original pusher. The [protocol](../after_fault/PROTOCOL.md) separates fitting, normal evaluation and the healthy-history replay. The final command writes the [recovery counts](../../results/after_fault/transitions.csv) and paired effects.

```sh
python -m experiments.after_fault.forks fit --workers 4
python -m experiments.after_fault.learn
python -m experiments.after_fault.forks eval --workers 4
python -m experiments.after_fault.sham
python -m experiments.after_fault.report
```

### Wall contact and throughput

The full passage comparison uses the 16M checkpoints and one earlier GRU control. Rebuild the five 8M GRU checkpoints first. For a fresh run, use an empty output directory for these raw measurements. Run the two measurement passes with the same policies.

```sh
for seed in 0 1 2 3 4
do
    python -m experiments.longrun.recovery doorway gru "$seed"
done
python -m experiments.passage.effort --workers 4
python -m experiments.passage.effort_report
python -m experiments.passage.measure --workers 4
python -m experiments.passage.report
```

The report checks shared starts, crossings, finishes and seed assignments before writing [passage.csv](../../results/deadline/passage.csv). Read the `all` rows for all-start throughput. The [paired table](../../results/deadline/paired_deliveries.csv) restricts each comparison to starts where both controllers delivered.
