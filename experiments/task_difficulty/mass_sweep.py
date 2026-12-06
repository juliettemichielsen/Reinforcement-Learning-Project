
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import vmas
from tensordict import TensorDict

from experiments.hint_ablation.evaluate import Branch, commands
from experiments.protocol import ROOT, write_csv
from experiments.teacher_exposure.evaluate import CASES
from experiments.training import sha
from transport.faulty_transport import FaultyTransport
from transport.position_teacher import HINT_KEY
from transport.teacher_rollout import load_actor


class MassBranch(Branch):

    def observe(self, observations):
        self.obs = torch.stack(observations, dim=1)
        self.input = TensorDict(
            {"agents": {"observation": self.obs}},
            batch_size=[self.obs.shape[0]]
        )

    def __init__(self, layout, mass, size, horizon):
        self.horizon = horizon

        self.env = vmas.make_env(
            scenario=FaultyTransport(),
            num_envs=size,
            n_agents=4,
            device="cpu",
            seed=layout,
            continuous_actions=True,
            n_faulty=0,
            fault_mode="adversarial",
            package_mass=mass
        )

        self.observe(self.env.reset())

        # Verify that the simulator actually uses the requested mass.
        if float(self.crate.mass) != mass:
            raise ValueError("Incorrect crate mass")

        self.time = torch.full((size,), horizon + 1)
        self.distance = self.current_distance()


def extended_runs(seeds):
    folder = ROOT / "position_study/extended_training"

    for seed in seeds:
        for stem in (
            "healthy_teacher",
            "exposed_teacher",
            "healthy_student_6m6",
            "exposed_student_6m6",
            "direct_student"
        ):
            yield folder / f"{stem}_s{seed}"


@torch.no_grad()
def score(actor, layout, size, mass, horizon):

    # Select identical faulty robots across matched experiments.
    first = torch.randint(
        4, (size,),
        generator=torch.Generator().manual_seed(layout + 1)
    )

    offset = torch.randint(
        1, 4, (size,),
        generator=torch.Generator().manual_seed(layout + 2)
    )

    victims = torch.stack(
        (first, (first + offset) % 4), dim=1
    )

    initial_action = None
    state = None
    rows = []

    for condition, count, duration in CASES:

        batch = MassBranch(layout, mass, size, horizon)

        signature = batch.fingerprint()

        if state is not None and signature != state:
            raise ValueError("Initial layouts differ")

        state = signature

        mask = batch.env.scenario.faulty
        mask.scatter_(1, victims[:, :count], True)

        if not mask.sum(1).eq(count).all():
            raise ValueError("Incorrect number of faulty robots")

        for step in range(horizon):

            # Restore failed drives after the fault duration.
            if step == duration:
                mask.zero_()

            # Follow the team's teacher evaluation convention.
            if HINT_KEY in actor.in_keys:
                batch.input.set(
                    HINT_KEY, torch.zeros(size, 4, 4)
                )

            action = commands(actor, batch)

            if step == 0:
                if initial_action is not None:
                    if not torch.equal(action, initial_action):
                        raise ValueError("Initial actions differ")

                initial_action = action.clone()

            batch.step(action, step)

            if batch.time.le(horizon).all():
                break

        for scene, delivery in enumerate(batch.time.tolist()):
            rows.append(dict(
                layout=layout,
                scene=scene,
                mass=mass,
                condition=condition,
                affected_first=int(first[scene]) if count else -1,
                affected_second=(
                    int(victims[scene, 1]) if count == 2 else -1
                ),
                start_hash=state,
                horizon=horizon,
                delivery_step=delivery
            ))

    return rows


def main():

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--runs", type=Path, nargs="+")
    group.add_argument("--extended-seeds", type=int, nargs="+")

    parser.add_argument(
        "--masses", type=int, nargs="+", default=[10, 15, 20]
    )
    parser.add_argument(
        "--layouts", type=int, nargs="+", default=[831501]
    )
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=300)

    args = parser.parse_args()

    if min(args.masses) < 1 or args.episodes < 1 or args.horizon < 300:
        parser.error("Use positive masses and episodes, horizon >= 300")

    if args.extended_seeds:
        runs = list(extended_runs(args.extended_seeds))
    else:
        runs = args.runs or [ROOT / "runs/baseline"]

    missing = [
        str(run / filename)
        for run in runs
        for filename in ("policy.pt", "config.json")
        if not (run / filename).is_file()
    ]

    if missing:
        parser.error("Missing checkpoint files:\n" + "\n".join(missing))

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    output = ROOT / "position_study/task_difficulty"
    output.mkdir(parents=True, exist_ok=True)

    starts = {}

    for run in runs:

        digest = sha(run / "policy.pt")
        actor, cfg = load_actor(run, "cpu")

        if cfg.n_agents != 4:
            raise ValueError("This experiment requires four robots")

        for layout in args.layouts:
            for mass in args.masses:

                path = output / (
                    f"{run.name}_{digest[:12]}_layout{layout}"
                    f"_m{mass}_n{args.episodes}_h{args.horizon}.csv"
                )

                # Resume an interrupted experiment.
                if path.exists():
                    with path.open(newline="") as stream:
                        rows = list(csv.DictReader(stream))
                else:
                    rows = [
                        dict(
                            policy=run.name,
                            checkpoint_sha256=digest,
                            **row
                        )
                        for row in score(
                            actor, layout, args.episodes,
                            mass, args.horizon
                        )
                    ]

                expected = {
                    (name, i)
                    for name, _, _ in CASES
                    for i in range(args.episodes)
                }

                if (
                    len(rows) != len(expected)
                    or {
                        (r["condition"], int(r["scene"]))
                        for r in rows
                    } != expected
                    or any(
                        r["checkpoint_sha256"] != digest
                        or int(r["mass"]) != mass
                        or int(r["layout"]) != layout
                        or int(r["horizon"]) != args.horizon
                        for r in rows
                    )
                ):
                    raise ValueError(f"Inconsistent results: {path}")

                signature = starts.setdefault(
                    layout, rows[0]["start_hash"]
                )

                if any(r["start_hash"] != signature for r in rows):
                    raise ValueError(
                        "Initial layouts differ across policies or masses"
                    )

                if not path.exists():
                    with TemporaryDirectory(dir=output) as tmp:
                        staged = Path(tmp) / "episodes.csv"
                        write_csv(staged, rows)
                        staged.replace(path)

                for name, _, _ in CASES:
                    times = [
                        int(r["delivery_step"])
                        for r in rows if r["condition"] == name
                    ]

                    delivered = sum(t <= 300 for t in times)

                    print(
                        f"{run.name} | mass={mass} | "
                        f"{name} | delivered={delivered}/{len(times)}",
                        flush=True
                    )

    print(f"Results saved in: {output}")


if __name__ == "__main__":
    main()
