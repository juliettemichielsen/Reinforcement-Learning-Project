
"""Train and evaluate extra angular actuator noise on the scenario database."""

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

import torch

from experiments.database import train as dbtrain
from experiments.database import run as dbrun
from transport.database import read_manifest, SCENARIOS
from transport.scheduled import ScheduledOpen


class AngularOpen(ScheduledOpen):
    """Native scheduled faults and Gaussian noise, plus one hidden angular fault."""

    def __init__(self, *, probability, angle, hold, start, training=False):
        super().__init__()
        self.probability = probability
        self.angle = angle
        self.hold = hold
        self.start = start
        self.training = training

    def make_world(self, batch_dim, device, **kwargs):
        seed = int(kwargs.get("noise_seed", 0))
        world = super().make_world(batch_dim, device, **kwargs)

        self.angular_rng = torch.Generator(device=device).manual_seed(seed + 800003)
        self.victim = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.onset = torch.zeros_like(self.victim)
        self.first = torch.full_like(self.victim, -1)
        self.enabled = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        self.angles = torch.zeros((batch_dim, 75), device=device)

        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)

        rows = slice(None) if env_index is None else env_index
        shape = self.victim[rows].shape
        dev, g = self.victim.device, self.angular_rng

        self.victim[rows] = torch.randint(
            len(self.world.agents), shape, device=dev, generator=g
        )

        self.enabled[rows] = (
            torch.rand(shape, device=dev, generator=g) < self.probability
        )

        self.onset[rows] = torch.randint(
            151, shape, device=dev, generator=g
        )

        bound = torch.full(shape, float(self.angle), device=dev)

        if self.training:
            bound *= torch.where(
                torch.rand(shape, device=dev, generator=g) < .5,
                .5,
                1.
            )

        draws = 2 * torch.rand(
            (*shape, 75), device=dev, generator=g
        ) - 1

        self.angles[rows] = (
            draws * bound.unsqueeze(-1) * math.pi / 180
        )

        self.first[rows] = -1

    def process_action(self, agent):
        i = self.world.agents.index(agent)

        # Native event checker uses zero-based action indices.
        if i == 0:
            event = (
                self.t >= self.onset
                if self.start == "random"
                else self._event(self.start)
            )

            new = self.enabled & (self.first < 0) & event
            self.first[new] = self.t[new]

        super().process_action(agent)

        elapsed = self.t - 1 - self.first

        # Preserve existing native scheduled faults.
        active = (
            (self.first >= 0)
            & (elapsed >= 0)
            & (elapsed < 75)
        )

        active &= (self.victim == i) & ~self.faulty[:, i]

        idx = (elapsed // self.hold).clamp(0, 74)
        e = self.angles.gather(1, idx[:, None]).squeeze(1)

        u = agent.action.u
        x, y = u.unbind(-1)

        rotated = torch.stack(
            (
                e.cos() * x - e.sin() * y,
                e.sin() * x + e.cos() * y,
            ),
            dim=-1
        )

        # Rotate after native noise/clamping, preserving force magnitude.
        agent.action.u = torch.where(active[:, None], rotated, u)


# ============================================================
# 1. MAPPO TRAINING
# ============================================================

def train(argv):
    p = argparse.ArgumentParser()

    p.add_argument(
        "--arm",
        required=True,
        choices=["control", "jitter", "persistent"]
    )

    a, rest = p.parse_known_args(argv)

    hold = 15 if a.arm == "persistent" else 1
    prob = 0. if a.arm == "control" else .75

    spec = dict(
        probability=prob,
        angle=90,
        hold=hold,
        start="random",
        training=True
    )

    original_args = dbtrain.get_args
    original_base = dbtrain.base_args

    def get_args():
        args = original_args()

        if args.env != "open" or args.robots != 4:
            raise SystemExit(
                "This study uses open-floor four-robot missions."
            )

        if args.init_actor != "none":
            raise SystemExit(
                "Use --init_actor none for matched training from scratch."
            )

        if args.frames_per_round // 300 * 300 < 1000:
            raise SystemExit(
                "Use at least 1200 frames per round."
            )

        if args.n_iters < 1:
            raise SystemExit(
                "Use at least one iteration."
            )

        if (Path("runs") / args.run_name).exists():
            raise SystemExit(
                "Run directory already exists; choose a new run_name."
            )

        return args

    def base_args(args):
        b = original_base(args)

        b.model_random_arm = a.arm
        b.angular_training = spec

        return b

    with patch.object(sys, "argv", ["database_train", *rest]), \
         patch.object(dbtrain, "get_args", get_args), \
         patch.object(dbtrain, "base_args", base_args), \
         patch.dict(SCENARIOS, {"open": lambda: AngularOpen(**spec)}):

        dbtrain.main()


# ============================================================
# 2. MILESTONE-TRIGGERED EVALUATION
# ============================================================

def evaluate(argv):
    p = argparse.ArgumentParser()

    p.add_argument("--who", nargs="+", required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--manifest", default=dbtrain.MANIFEST)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)

    p.add_argument(
        "--quick",
        action="store_true",
        help="Only healthy and early +/-90 hold 1/75"
    )

    a = p.parse_args(argv)

    if a.episodes < 1:
        p.error("--episodes must be positive")

    rows = read_manifest(
        a.manifest,
        split=a.split,
        env="open",
        robots="4",
        faults="healthy"
    )

    if not rows:
        p.error("No healthy rows for this split")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)

    stages = {
        "approach": "step:0",
        "contact": "contact",
        "transport50": "progress:0.5",
        "goal80": "progress:0.8",
    }

    cases = [("healthy", 0, 1, "step:0")] + [
        (stage, angle, hold, event)
        for stage, event in stages.items()
        for angle in (45, 90)
        for hold in (1, 15, 75)
    ]

    if a.quick:
        cases = [cases[0]] + [
            c for c in cases[1:]
            if c[0] == "approach"
            and c[1] == 90
            and c[2] in (1, 75)
        ]

    episode_rows, summaries = [], []

    for who in a.who:
        cfg = dbrun.load_config(who)

        for stage, angle, hold, event in cases:
            results = []

            for row in rows:
                captured = []

                def factory():
                    scn = AngularOpen(
                        probability=float(angle > 0),
                        angle=angle,
                        hold=hold,
                        start=event
                    )

                    captured.append(scn)
                    return scn

                with patch.dict(SCENARIOS, {"open": factory}):
                    eps = dbrun.run_row(
                        row,
                        who,
                        a.episodes,
                        device=a.device,
                        cfg=cfg
                    )

                first = captured[-1].first.cpu().tolist()

                for e, onset in zip(eps, first):
                    cap = int(e["steps_to_delivery"] or 300)

                    e.update(
                        stage=stage,
                        angle=angle,
                        hold=hold,
                        angular_onset=onset,
                        capped_time=cap,
                        eligible=int(0 <= onset < cap)
                    )

                    results.append(e)

            episode_rows.extend(results)

            print(
                who,
                stage,
                angle,
                hold,
                "cases",
                len(results),
                flush=True
            )

        # Pair every angular episode with its own policy's control.
        own = [
            e for e in episode_rows
            if e["who"] == who
        ]

        clean = {
            (e["id"], e["episode"]): e
            for e in own
            if e["angle"] == 0
        }

        for stage, angle, hold, _ in cases:
            for background in sorted({r["noise"] for r in rows}):

                group = [
                    e for e in own
                    if (
                        e["stage"],
                        e["angle"],
                        e["hold"],
                        e["noise"]
                    ) == (
                        stage,
                        angle,
                        hold,
                        background
                    )
                ]

                twins = [
                    clean[e["id"], e["episode"]]
                    for e in group
                ]

                eligible = [
                    (e, h)
                    for e, h in zip(group, twins)
                    if e["eligible"]
                ]

                summaries.append(dict(
                    who=who,
                    stage=stage,
                    angle=angle,
                    hold=hold,
                    noise=background,
                    episodes=len(group),
                    eligible=len(eligible),

                    success_pct=100 * mean(
                        e["delivered"] for e in group
                    ),

                    healthy_pct=100 * mean(
                        h["delivered"] for h in twins
                    ),

                    success_drop_pp=100 * mean(
                        h["delivered"] - e["delivered"]
                        for e, h in zip(group, twins)
                    ),

                    capped_delay=mean(
                        e["capped_time"] - h["capped_time"]
                        for e, h in zip(group, twins)
                    ),

                    eligible_delay=mean(
                        e["capped_time"] - h["capped_time"]
                        for e, h in eligible
                    ) if eligible else ""
                ))

        dbrun.write(
            str(out / "episodes.csv"),
            episode_rows
        )

        dbrun.write(
            str(out / "summary.csv"),
            summaries
        )


# ============================================================
# 3. MATCHED TRAINING-SEED ANALYSIS
# ============================================================

def analyse(argv):
    """Compare matched training seeds without pooling rollouts."""

    p = argparse.ArgumentParser()

    p.add_argument(
        "--input",
        required=True,
        help="Evaluation output directory"
    )

    a = p.parse_args(argv)
    root = Path(a.input)

    with (root / "summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))

    cfgs = {
        r["who"]: dbrun.load_config(r["who"])
        for r in rows
    }

    groups = {}

    for r in rows:
        cfg = cfgs[r["who"]]
        arm = cfg.model_random_arm

        key = (
            r["stage"],
            int(r["angle"]),
            int(r["hold"]),
            r["noise"]
        )

        cell = groups.setdefault(key, {}).setdefault(arm, {})

        if cfg.seed in cell:
            raise SystemExit(
                "Duplicate training seed within arm"
            )

        cell[cfg.seed] = r

    summary = []

    for (stage, angle, hold, noise), arms in groups.items():

        if set(arms) != {"control", "jitter", "persistent"}:
            raise SystemExit(
                "Analysis requires all three training arms"
            )

        seeds = set(arms["control"])

        if any(set(c) != seeds for c in arms.values()):
            raise SystemExit(
                "Training seed banks must be identical"
            )

        for arm in ("jitter", "persistent"):
            control = arms["control"]
            treatment = arms[arm]

            success_gain = [
                float(treatment[s]["success_pct"])
                - float(control[s]["success_pct"])
                for s in sorted(seeds)
            ]

            saved_drop = [
                float(control[s]["success_drop_pp"])
                - float(treatment[s]["success_drop_pp"])
                for s in sorted(seeds)
            ]

            saved_delay = [
                float(control[s]["capped_delay"])
                - float(treatment[s]["capped_delay"])
                for s in sorted(seeds)
            ]

            summary.append(dict(
                stage=stage,
                angle=angle,
                hold=hold,
                noise=noise,
                treatment=arm,
                training_seeds=len(seeds),

                mean_success_gain_pp=mean(success_gain),

                sd_success_gain_pp=stdev(success_gain)
                if len(seeds) > 1 else "",

                mean_penalty_saved_pp=mean(saved_drop),

                sd_penalty_saved_pp=stdev(saved_drop)
                if len(seeds) > 1 else "",

                mean_delay_saved=mean(saved_delay)
            ))

    dbrun.write(
        str(root / "training_comparison.csv"),
        summary
    )

    print("Saved", root / "training_comparison.csv")


# ============================================================
# 4. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":
    commands = {
        "train": train,
        "evaluate": evaluate,
        "analyse": analyse
    }

    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(
            "Usage: python -m experiments.model_random.database_noise "
            "{train,evaluate,analyse} ..."
        )

    commands[sys.argv[1]](sys.argv[2:])
