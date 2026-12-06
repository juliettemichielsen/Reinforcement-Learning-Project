
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from experiments.task_difficulty.mass_sweep import (
    MassBranch, extended_runs
)
from experiments.hint_ablation.evaluate import commands
from experiments.protocol import ROOT, write_csv
from experiments.training import sha
from transport.position_teacher import HINT_KEY
from transport.teacher_rollout import load_actor


GAINS = (1.0, 0.75, 0.5, 0.25)
DURATION = 150


@torch.no_grad()
def score(actor, layout, mass, size, horizon):

    victims = torch.randint(
        4, (size,),
        generator=torch.Generator().manual_seed(layout + 1)
    )

    indices = torch.arange(size)
    initial_state = None
    rows = []

    for gain in GAINS:

        batch = MassBranch(layout, mass, size, horizon)

        signature = batch.fingerprint()

        if initial_state is not None and initial_state != signature:
            raise ValueError("Initial layouts do not match")

        initial_state = signature

        for step in range(horizon):

            if HINT_KEY in actor.in_keys:
                batch.input.set(
                    HINT_KEY, torch.zeros(size, 4, 4)
                )

            action = commands(actor, batch)

            # Hidden partial actuator degradation.
            if gain < 1 and step < DURATION:
                action = action.clone()
                action[indices, victims] *= gain

            batch.step(action, step)

            if batch.time.le(horizon).all():
                break

        for scene, delivery in enumerate(batch.time.tolist()):
            rows.append(dict(
                layout=layout,
                scene=scene,
                mass=mass,
                gain=gain,
                victim=int(victims[scene]),
                horizon=horizon,
                start_hash=signature,
                delivery_step=delivery
            ))

    return rows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--extended-seeds", nargs="+", type=int)
    parser.add_argument(
        "--masses", nargs="+", type=int,
        default=[10, 15, 20, 25, 30]
    )
    parser.add_argument(
        "--layouts", nargs="+", type=int,
        default=[931501, 931519, 931537, 931553, 931571]
    )
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=900)

    args = parser.parse_args()

    if min(args.masses) < 1 or args.episodes < 1 or args.horizon < 300:
        parser.error("Invalid experiment parameters")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    runs = (
        list(extended_runs(args.extended_seeds))
        if args.extended_seeds else [
            ROOT / "runs/baseline",
            ROOT / "position_study/budget_3m/type_side_s201"
        ]
    )

    for run in runs:
        for filename in ("policy.pt", "config.json"):
            if not (run / filename).is_file():
                parser.error(f"Missing {run / filename}")

    folder = ROOT / "position_study/task_difficulty/unseen_actuator"
    folder.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    signatures = {}
    victims = {}

    expected = {
        (gain, i)
        for gain in GAINS
        for i in range(args.episodes)
    }

    for run in runs:

        actor, cfg = load_actor(run, "cpu")

        if cfg.n_agents != 4:
            raise ValueError("Expected four robots")

        digest = sha(run / "policy.pt")

        for layout in args.layouts:
            for mass in args.masses:

                path = folder / (
                    f"{run.name}_{digest[:12]}_layout{layout}"
                    f"_m{mass}_n{args.episodes}_h{args.horizon}.csv"
                )

                if path.exists():
                    with path.open(newline="") as stream:
                        rows = list(csv.DictReader(stream))
                else:
                    rows = [
                        dict(
                            policy=run.name,
                            checkpoint_sha256=digest,
                            **r
                        )
                        for r in score(
                            actor, layout, mass,
                            args.episodes, args.horizon
                        )
                    ]

                lookup = {
                    (float(r["gain"]), int(r["scene"])): r
                    for r in rows
                }

                if len(rows) != len(expected) or set(lookup) != expected:
                    raise ValueError(f"Incomplete batch: {path}")

                for (gain, scene), row in lookup.items():

                    if (
                        row["policy"] != run.name
                        or row["checkpoint_sha256"] != digest
                        or int(row["mass"]) != mass
                        or int(row["layout"]) != layout
                        or int(row["horizon"]) != args.horizon
                    ):
                        raise ValueError(f"Wrong parameters: {path}")

                    if signatures.setdefault(
                        layout, row["start_hash"]
                    ) != row["start_hash"]:
                        raise ValueError("Different starting layouts")

                    if victims.setdefault(
                        (layout, scene), int(row["victim"])
                    ) != int(row["victim"]):
                        raise ValueError("Different affected robots")

                    t = int(row["delivery_step"])
                    h = int(lookup[1.0, scene]["delivery_step"])

                    if not 1 <= t <= args.horizon + 1:
                        raise ValueError("Invalid delivery time")

                    groups[run.name, mass, gain].append((t, h))

                if not path.exists():
                    with TemporaryDirectory(dir=folder) as tmp:
                        staged = Path(tmp) / "episodes.csv"
                        write_csv(staged, rows)
                        staged.replace(path)

                print(
                    f"{run.name} mass={mass} layout={layout} complete",
                    flush=True
                )

    summary = []

    for (policy, mass, gain), pairs in sorted(groups.items()):

        summary.append(dict(
            policy=policy,
            mass=mass,
            gain=gain,
            episodes=len(pairs),
            success_300_pct=100 * mean(t <= 300 for t, _ in pairs),
            success_horizon_pct=100 * mean(
                t <= args.horizon for t, _ in pairs
            ),
            capped_time=mean(
                min(t, args.horizon) for t, _ in pairs
            ),
            fault_delay=mean(
                min(t, args.horizon) - min(h, args.horizon)
                for t, h in pairs
            )
        ))

    total = sum(r["episodes"] for r in summary)

    out = (
        ROOT / "results/task_difficulty/unseen_actuator"
        / f"mass_{total}_episodes"
    )

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", summary)

    print(f"Verified {total} episodes. Results: {out}")


if __name__ == "__main__":
    main()
