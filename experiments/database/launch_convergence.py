"""Resumable GPU training and statistical convergence monitoring."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from experiments.database.convergence import check


MODELS = ["attention", "uniform", "matched_mlp"]
SEEDS = [0, 1, 2]

FRAMES_PER_ROUND = 79200
INTERVAL = 4
MAX_ITERS = 555
EPISODES = 20

ROOT = Path("results/convergence_gpu")
ROOT.mkdir(parents=True, exist_ok=True)


def execute(module, arguments):
    command = [
        sys.executable, "-u", "-m", module
    ] + arguments

    subprocess.run(command, check=True)


def run_name(model, seed):
    return f"convergence_gpu_{model}_s{seed}"


def train(model, seed, target):

    name = run_name(model, seed)
    directory = Path("runs") / name

    snapshot = (
        directory / "checkpoints"
        / f"iter_{target:06d}"
    )

    state = directory / "training_state.pt"

    if state.exists() and snapshot.exists():
        import torch

        saved = torch.load(
            state,
            map_location="cpu",
            weights_only=False
        )

        if saved["next_iter"] >= target:
            if (snapshot / "policy.pt").exists():
                return name

    args = [
        "--env", "open",
        "--robots", "4",
        "--critic_type", model,
        "--run_name", name,
        "--init_actor", "none",
        "--n_iters", str(target),
        "--frames_per_round", str(FRAMES_PER_ROUND),
        "--checkpoint_every", str(INTERVAL),
        "--device", "cuda",
        "--seed", str(seed)
    ]

    if state.exists():
        args.append("--resume")

    execute(
        "experiments.database.train_convergence",
        args
    )

    return name


def read_score(path):

    with path.open() as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 24:
        raise ValueError(f"Incomplete evaluation: {path}")

    if len({r["id"] for r in rows}) != 24:
        raise ValueError(f"Duplicate missions: {path}")

    if any(
        int(r["episodes"]) != EPISODES
        or r["split"] != "dev"
        or r["env"] != "open"
        or r["robots"] != "4"
        for r in rows
    ):
        raise ValueError(f"Invalid evaluation: {path}")

    scores = np.array([
        float(r["delivered"]) for r in rows
    ])

    if not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores: {path}")

    return float(scores.mean())


def evaluate(name, target):

    who = f"{name}/checkpoints/iter_{target:06d}"

    out = ROOT / name / f"iter_{target:06d}"
    summary = out / "summary.csv"

    if not summary.exists():
        execute(
            "experiments.database.run_convergence",
            [
                "--who", who,
                "--split", "dev",
                "--env", "open",
                "--robots", "4",
                "--episodes", str(EPISODES),
                "--no_twins",
                "--device", "cuda",
                "--out", str(out)
            ]
        )

    return read_score(summary)


def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2)
    )

    temporary.replace(path)


def main():

    curves = {
        model: {seed: [] for seed in SEEDS}
        for model in MODELS
    }

    consecutive = {model: 0 for model in MODELS}
    stopped = set()
    history = []

    targets = [16, 32] + list(
        range(48, MAX_ITERS + 1, INTERVAL)
    )

    if targets[-1] != MAX_ITERS:
        targets.append(MAX_ITERS)

    for target in targets:

        frames = target * FRAMES_PER_ROUND

        print(
            f"\n===== MILESTONE: {frames:,} FRAMES =====",
            flush=True
        )

        for model in MODELS:

            if model in stopped:
                continue

            for seed in SEEDS:

                print(
                    f"\nMODEL={model} SEED={seed} "
                    f"TARGET={target}",
                    flush=True
                )

                name = train(model, seed, target)
                score = evaluate(name, target)

                curves[model][seed].append(score)

                print(
                    f"DEV SUCCESS: {100 * score:.2f}%",
                    flush=True
                )

            matrix = np.array([
                curves[model][seed]
                for seed in SEEDS
            ])

            if target < 48 or target % INTERVAL != 0:
                result = {"eligible": False, "stable": False}
            else:
                result = check(matrix[:, 2:], frames)

            result.update({
                "model": model,
                "iteration": target,
                "frames": frames,
                "seed_scores": matrix[:, -1].tolist(),
                "success_mean": float(matrix[:, -1].mean()),
                "success_std": float(matrix[:, -1].std(ddof=1))
            })

            # Only use regularly spaced evaluations
            # for statistical convergence checks.
            if target % INTERVAL == 0:
                if result["stable"]:
                    consecutive[model] += 1
                else:
                    consecutive[model] = 0

            result["consecutive_stable"] = consecutive[model]

            if consecutive[model] >= 2:
                result["status"] = "converged"
                stopped.add(model)

            elif target == MAX_ITERS:
                result["status"] = "budget_reached"

            else:
                result["status"] = "training"

            history.append(result)

            save_json(ROOT / "history.json", history)
            save_json(ROOT / "curves.json", curves)

            print(
                json.dumps(result, indent=2),
                flush=True
            )

        if len(stopped) == len(MODELS):
            print("ALL ARCHITECTURES CONVERGED")
            break

    print("EXPERIMENT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
