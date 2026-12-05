
"""Matched robustness study of angular noise and sudden random-drive replacement."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
import vmas
from tensordict import TensorDict

from experiments.hint_ablation.evaluate import Branch, commands
from experiments.protocol import ROOT, write_csv
from experiments.training import sha
from transport.faulty_transport import FaultyTransport
from transport.position_teacher import HINT_KEY, HINT_WIDTH
from transport.teacher_rollout import load_actor

DURATION = 75
STAGES = ("early", "middle", "late", "random")
ANGLES = (15, 45, 90)

CASES = [("healthy", "none", 0)] + [
    (mode, stage, angle)
    for stage in STAGES
    for mode, angle in [("direction", a) for a in ANGLES]
    + [("replacement", 0)]
]


class NoiseTransport(FaultyTransport):
    def process_action(self, agent):
        super().process_action(agent)

        i = self.world.agents.index(agent)
        active = (self.active & (self.victim == i)).unsqueeze(-1)
        u = agent.action.u

        if self.mode == "direction":
            c, s = self.angle.cos(), self.angle.sin()
            changed = torch.stack(
                (c * u[:, 0] - s * u[:, 1],
                 s * u[:, 0] + c * u[:, 1]),
                dim=-1
            )
        elif self.mode == "replacement":
            changed = self.random_force * agent.action.u_range_tensor
        else:
            return

        agent.action.u = torch.where(active, changed, u)


class NoiseBranch(Branch):
    def observe(self, observations):
        self.obs = torch.stack(observations, dim=1)
        self.input = TensorDict(
            {"agents": {"observation": self.obs}},
            batch_size=[self.obs.shape[0]]
        )

    def __init__(self, layout, mass, size, horizon):
        self.horizon = horizon

        self.env = vmas.make_env(
            scenario=NoiseTransport(),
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
        self.time = torch.full((size,), horizon + 1)
        self.distance = self.current_distance()

        if float(self.crate.mass) != mass:
            raise ValueError("Wrong crate mass")

        self.env.scenario.mode = "healthy"


@torch.no_grad()
def score(actor, layout, mass, size, horizon):
    rng = lambda stream: torch.Generator().manual_seed(
        layout * 100 + stream
    )

    victims = torch.randint(4, (size,), generator=rng(1))
    random_onset = torch.randint(151, (size,), generator=rng(2))

    noise = 2 * torch.rand(
        (DURATION, size), generator=rng(3)
    ) - 1

    random_force = 2 * torch.rand(
        (DURATION, size, 2), generator=rng(4)
    ) - 1

    index = torch.arange(size)
    starts = {"early": 0, "middle": 75, "late": 150, "none": -1}

    signature = None
    records = []
    healthy = None

    for mode, stage, angle in CASES:
        branch = NoiseBranch(layout, mass, size, horizon)
        state = branch.fingerprint()

        if signature is not None and state != signature:
            raise ValueError("Initial states differ")

        signature = state

        onset = (
            random_onset if stage == "random"
            else torch.full((size,), starts[stage])
        )

        scenario = branch.env.scenario
        scenario.mode = mode
        scenario.victim = victims

        for step in range(horizon):
            relative = step - onset

            scenario.active = (
                (mode != "healthy")
                & (relative >= 0)
                & (relative < DURATION)
            )

            offset = relative.clamp(0, DURATION - 1)

            scenario.angle = (
                noise[offset, index] * (angle * torch.pi / 180)
            )

            scenario.random_force = random_force[offset, index]

            if HINT_KEY in actor.in_keys:
                branch.input.set(
                    HINT_KEY, torch.zeros(size, 4, HINT_WIDTH)
                )

            branch.step(commands(actor, branch), step)

            if branch.time.le(horizon).all():
                break

        times = branch.time.tolist()

        if mode == "healthy":
            healthy = times

        for i, t in enumerate(times):
            start = int(onset[i])

            if (
                mode != "healthy"
                and min(t, healthy[i]) <= start
                and t != healthy[i]
            ):
                raise ValueError(
                    "Fault affected delivery before its scheduled onset"
                )

            records.append(dict(
                layout=layout,
                scene=i,
                mass=mass,
                mode=mode,
                stage=stage,
                angle_deg=angle,
                onset=start,
                duration=0 if mode == "healthy" else DURATION,
                victim=int(victims[i]),
                start_hash=state,
                horizon=horizon,
                delivery_step=t,
                healthy_step=healthy[i]
            ))

    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--runs", type=Path, nargs="+",
        default=[
            ROOT / "runs/baseline",
            ROOT / "position_study/budget_3m/type_side_s201"
        ]
    )

    parser.add_argument("--masses", type=int, nargs="+", default=[10])
    parser.add_argument("--layouts", type=int, nargs="+", default=[951501])
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=300)

    args = parser.parse_args()

    if min(args.masses) <= 0 or args.episodes <= 0 or args.horizon < 300:
        parser.error("Use positive masses and episodes; horizon >= 300")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    raw = ROOT / "position_study/model_random"
    raw.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    hashes = {}
    schedules = {}

    expected = {
        (mode, stage, angle, i)
        for mode, stage, angle in CASES
        for i in range(args.episodes)
    }

    for run in args.runs:
        actor, cfg = load_actor(run, "cpu")

        if cfg.n_agents != 4:
            raise ValueError("Expected four robots")

        digest = sha(run / "policy.pt")

        for layout in args.layouts:
            for mass in args.masses:
                name = (
                    f"{run.name}_{digest[:12]}"
                    f"_layout{layout}_m{mass}"
                    f"_n{args.episodes}_h{args.horizon}.csv"
                )

                path = raw / name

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

                keys = {
                    (r["mode"], r["stage"],
                     int(r["angle_deg"]), int(r["scene"]))
                    for r in rows
                }

                if len(rows) != len(expected) or keys != expected:
                    raise ValueError(f"Incomplete batch: {path}")

                healthy_times = {
                    int(r["scene"]): int(r["delivery_step"])
                    for r in rows
                    if r["mode"] == "healthy"
                }

                for r in rows:
                    if (
                        r["checkpoint_sha256"] != digest
                        or r["policy"] != run.name
                        or int(r["layout"]) != layout
                        or int(r["mass"]) != mass
                        or int(r["horizon"]) != args.horizon
                    ):
                        raise ValueError(f"Wrong parameters: {path}")

                    if hashes.setdefault(layout, r["start_hash"]) != r["start_hash"]:
                        raise ValueError("Mismatched initial states")

                    scene, t, h, onset = (
                        int(r[x]) for x in (
                            "scene", "delivery_step",
                            "healthy_step", "onset"
                        )
                    )

                    if h != healthy_times[scene] or not 1 <= t <= args.horizon + 1:
                        raise ValueError("Invalid paired delivery time")

                    schedule = (
                        int(r["victim"]), onset, int(r["duration"])
                    )

                    if schedules.setdefault(
                        (layout, scene, r["stage"]), schedule
                    ) != schedule:
                        raise ValueError("Mismatched fault schedule")

                    if (
                        r["mode"] != "healthy"
                        and min(t, h) <= onset
                        and t != h
                    ):
                        raise ValueError("Fault affected delivery before onset")

                    key = (
                        run.name, mass, r["mode"],
                        r["stage"], int(r["angle_deg"])
                    )

                    groups[key].append((t, h, onset))

                if not path.exists():
                    with TemporaryDirectory(dir=raw) as tmp:
                        staged = Path(tmp) / "episodes.csv"
                        write_csv(staged, rows)
                        staged.replace(path)

                print(
                    f"{run.name} mass={mass} layout={layout} complete",
                    flush=True
                )

    cap = args.horizon
    summary = []

    for (p, m, mode, stage, angle), rows in sorted(groups.items()):
        risk = [(t, h, o) for t, h, o in rows if h > o]
        delay = lambda t, h: min(t, cap) - min(h, cap)

        summary.append(dict(
            policy=p,
            mass=m,
            mode=mode,
            stage=stage,
            angle_deg=angle,
            episodes=len(rows),
            at_risk=len(risk),
            success_300_pct=100 * mean(t <= 300 for t, _, _ in rows),
            success_horizon_pct=100 * mean(t <= cap for t, _, _ in rows),
            fault_delay=mean(delay(t, h) for t, h, _ in rows),
            at_risk_fault_delay=(
                mean(delay(t, h) for t, h, _ in risk) if risk else ""
            )
        ))

    total = sum(r["episodes"] for r in summary)

    out = ROOT / "results/model_random" / f"noise_{total}_episodes"
    out.mkdir(parents=True, exist_ok=True)

    write_csv(out / "summary.csv", summary)

    print(f"Verified {total} episodes. Results: {out}")


if __name__ == "__main__":
    main()
