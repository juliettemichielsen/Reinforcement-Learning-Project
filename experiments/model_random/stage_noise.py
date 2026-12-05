
"""Milestone-triggered angular faults with matched noise persistence."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from math import isfinite
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from experiments.model_random.evaluate import NoiseBranch, DURATION
from experiments.hint_ablation.evaluate import commands
from experiments.protocol import ROOT, write_csv
from experiments.training import sha
from transport.position_teacher import HINT_KEY, HINT_WIDTH
from transport.teacher_rollout import load_actor

STAGES = ("approach", "contact", "transport50", "goal80")
ANGLES = (45, 90)
BLOCKS = (1, 15, 75)
FOLLOWUP = 300

CASES = [("healthy", 0, 0)] + [
    (stage, angle, block)
    for stage in STAGES
    for angle in ANGLES
    for block in BLOCKS
]

RUNS = [
    ROOT / "runs/baseline",
    ROOT / "position_study/budget_3m/type_side_s201"
]


def actor_action(actor, branch, size):
    if HINT_KEY in actor.in_keys:
        branch.input.set(
            HINT_KEY, torch.zeros(size, 4, HINT_WIDTH)
        )
    return commands(actor, branch)


def selected_contact(branch, victims):
    world = branch.env.scenario.world

    touching = torch.stack([
        world.is_overlapping(agent, branch.crate).bool()
        for agent in world.agents
    ], dim=1)

    return touching.gather(1, victims[:, None]).squeeze(1)


@torch.no_grad()
def healthy_reference(actor, layout, size, horizon, victims):
    """Record the healthy trajectory and milestone times."""

    branch = NoiseBranch(layout, 10, size, horizon)
    scenario = branch.env.scenario
    initial_hash = branch.fingerprint()

    scenario.mode = "healthy"
    scenario.victim = victims
    scenario.active = torch.zeros(size, dtype=torch.bool)
    scenario.angle = torch.zeros(size)
    scenario.random_force = torch.zeros(size, 2)

    onsets = torch.full(
        (len(STAGES), size), -1, dtype=torch.long
    )
    onsets[0].zero_()

    d0 = branch.current_distance().clamp_min(1e-8)

    progress = torch.empty(horizon + 1, size)
    observations = torch.empty(
        (horizon + 1, *branch.obs.shape)
    )

    try:
        for step in range(horizon + 1):
            q = 1 - branch.distance / d0

            progress[step] = q
            observations[step] = branch.obs

            pending = branch.time > horizon

            if step <= horizon - FOLLOWUP:
                events = (
                    selected_contact(branch, victims),
                    q >= 0.5,
                    q >= 0.8
                )

                for k, event in enumerate(events, start=1):
                    onsets[k].masked_fill_(
                        (onsets[k] < 0) & pending & event,
                        step
                    )

            if step == horizon:
                break

            if not pending.any():
                progress[step:] = q
                observations[step:] = branch.obs
                break

            branch.step(
                actor_action(actor, branch, size), step
            )

        return (
            initial_hash,
            d0,
            onsets,
            progress,
            observations,
            branch.time.clone()
        )

    finally:
        close = getattr(branch.env, "close", None)
        if close is not None:
            close()


@torch.no_grad()
def faulted(
    actor, layout, size, horizon, victims, onset,
    angle, block, noise, initial_hash, d0,
    clean_progress, clean_obs, clean_time
):
    """Replay the same initial scene with a directional fault."""

    eligible = onset >= 0

    if not eligible.any():
        missing = torch.full((size,), float("nan"))

        return (
            clean_time.clone(),
            torch.zeros(size, dtype=torch.long),
            missing,
            missing
        )

    branch = NoiseBranch(layout, 10, size, horizon)

    scenario = branch.env.scenario
    scenario.mode = "direction"
    scenario.victim = victims

    index = torch.arange(size)

    end_progress = torch.full((size,), float("nan"))
    post_progress = end_progress.clone()

    fault_actions = torch.zeros(size, dtype=torch.long)

    try:
        if branch.fingerprint() != initial_hash:
            raise ValueError(
                "Initial scene does not match healthy reference"
            )

        for step in range(horizon + 1):
            q = 1 - branch.distance / d0

            end_mask = eligible & (step == onset + DURATION)
            post_mask = eligible & (
                step == onset + 2 * DURATION
            )

            end_progress[end_mask] = q[end_mask]
            post_progress[post_mask] = q[post_mask]

            if step == horizon:
                break

            before_fault = (
                ((~eligible) | (step <= onset))
                & (clean_time > step)
            )

            if before_fault.any() and not torch.allclose(
                branch.obs[before_fault],
                clean_obs[step, before_fault],
                atol=1e-6,
                rtol=1e-6
            ):
                raise ValueError(
                    "Observations diverged before fault onset"
                )

            relative = step - onset

            active = (
                eligible
                & (relative >= 0)
                & (relative < DURATION)
            )

            active &= branch.time > horizon
            scenario.active = active

            # Angular noise remains fixed for 'block' actions.
            offset = (relative // block).clamp(
                0, DURATION - 1
            )

            scenario.angle = (
                noise[offset, index]
                * (angle * torch.pi / 180)
            )

            scenario.random_force = torch.zeros(size, 2)

            fault_actions += active.long()

            branch.step(
                actor_action(actor, branch, size), step
            )

        times = branch.time.clone()

        if not torch.equal(
            times[~eligible], clean_time[~eligible]
        ):
            raise ValueError(
                "A fault was applied to an ineligible scene"
            )

        if ((times <= onset) & eligible).any():
            raise ValueError(
                "Delivery occurred before scheduled fault onset"
            )

        end = (onset + DURATION).clamp(0, horizon)
        post = (onset + 2 * DURATION).clamp(0, horizon)

        return (
            times,
            fault_actions,
            clean_progress[end, index] - end_progress,
            clean_progress[post, index] - post_progress
        )

    finally:
        close = getattr(branch.env, "close", None)
        if close is not None:
            close()


@torch.no_grad()
def score(actor, layout, size, horizon):
    rng = lambda stream: torch.Generator().manual_seed(
        layout * 100 + stream
    )

    victims = torch.randint(
        4, (size,), generator=rng(1)
    )

    noise = 2 * torch.rand(
        (DURATION, size), generator=rng(2)
    ) - 1

    initial_hash, d0, onsets, progress, obs, clean = (
        healthy_reference(
            actor, layout, size, horizon, victims
        )
    )

    common = (onsets >= 0).all(dim=0)

    rows = []

    for stage, angle, block in CASES:
        onset = (
            onsets[STAGES.index(stage)]
            if stage != "healthy"
            else torch.full((size,), -1, dtype=torch.long)
        )

        if stage == "healthy":
            times = clean
            actual = torch.zeros(size, dtype=torch.long)
            loss = post_loss = torch.full(
                (size,), float("nan")
            )
        else:
            times, actual, loss, post_loss = faulted(
                actor, layout, size, horizon, victims,
                onset, angle, block, noise,
                initial_hash, d0, progress, obs, clean
            )

        for i in range(size):
            eligible = int(onset[i]) >= 0

            rows.append(dict(
                layout=layout,
                scene=i,
                mass=10,
                horizon=horizon,
                stage=stage,
                angle_deg=angle,
                block=block,
                onset=int(onset[i]),
                eligible=int(eligible),
                common_eligible=int(common[i]),
                victim=int(victims[i]),
                start_hash=initial_hash,
                fault_actions=int(actual[i]),
                delivery_step=int(times[i]),
                healthy_step=int(clean[i]),
                progress_loss_75=(
                    float(loss[i]) if eligible else ""
                ),
                progress_loss_150=(
                    float(post_loss[i]) if eligible else ""
                )
            ))

        print(
            f"layout {layout}: {stage}, "
            f"angle={angle}, block={block}",
            flush=True
        )

    return rows


def summarize(rows, horizon):
    eligible = [r for r in rows if int(r["eligible"])]

    common = [
        r for r in eligible if int(r["common_eligible"])
    ]

    t = lambda r: int(r["delivery_step"])
    h = lambda r: int(r["healthy_step"])
    deadline = lambda r: int(r["onset"]) + FOLLOWUP

    def avg(rs, fn):
        return mean(fn(r) for r in rs) if rs else ""

    def penalty(r):
        return 100 * (
            int(h(r) <= deadline(r))
            - int(t(r) <= deadline(r))
        )

    def delay(r):
        return (
            min(t(r), deadline(r))
            - min(h(r), deadline(r))
        )

    return dict(
        episodes=len(rows),
        eligible=len(eligible),
        common_eligible=len(common),
        exposure_pct=100 * len(eligible) / len(rows),

        success_300_pct=100 * mean(
            t(r) <= 300 for r in rows
        ),

        success_horizon_pct=100 * mean(
            t(r) <= horizon for r in rows
        ),

        eligible_success_drop_pp=avg(
            eligible, penalty
        ),

        common_success_drop_pp=avg(
            common, penalty
        ),

        eligible_delay=avg(eligible, delay),
        common_delay=avg(common, delay),

        mean_fault_actions=avg(
            eligible, lambda r: int(r["fault_actions"])
        ),

        progress_loss_75=avg(
            eligible, lambda r: float(r["progress_loss_75"])
        ),

        progress_loss_150=avg(
            eligible, lambda r: float(r["progress_loss_150"])
        ),

        common_progress_loss_75=avg(
            common, lambda r: float(r["progress_loss_75"])
        ),

        common_progress_loss_150=avg(
            common, lambda r: float(r["progress_loss_150"])
        )
    )


def validate_batch(rows, horizon):
    healthy = {
        int(r["scene"]): int(r["delivery_step"])
        for r in rows if r["stage"] == "healthy"
    }

    onset_by_stage = {}

    for r in rows:
        scene = int(r["scene"])
        stage = r["stage"]

        t, h, onset, eligible, actions = (
            int(r[k]) for k in (
                "delivery_step",
                "healthy_step",
                "onset",
                "eligible",
                "fault_actions"
            )
        )

        if h != healthy[scene] or not 1 <= t <= horizon + 1:
            raise ValueError("Invalid matched delivery time")

        if onset_by_stage.setdefault(
            (scene, stage), onset
        ) != onset:
            raise ValueError(
                "Inconsistent milestone onset across noise conditions"
            )

        if eligible != int(onset >= 0):
            raise ValueError("Incorrect eligibility flag")

        if eligible:
            if (
                not 0 <= onset <= horizon - FOLLOWUP
                or h <= onset
                or t <= onset
            ):
                raise ValueError("Invalid eligible milestone")

            if actions != min(DURATION, t - onset):
                raise ValueError(
                    "Incorrect number of fault actions"
                )

            if not all(
                isfinite(float(r[k]))
                for k in (
                    "progress_loss_75",
                    "progress_loss_150"
                )
            ):
                raise ValueError("Missing progress measurements")

        elif t != h or actions != 0 or onset != -1:
            raise ValueError(
                "Ineligible scene was disturbed"
            )

        if stage == "approach" and onset != 0:
            raise ValueError(
                "Approach must start at action zero"
            )

        if stage == "healthy" and onset != -1:
            raise ValueError(
                "Healthy scene cannot have a fault onset"
            )

    for r in rows:
        common = all(
            onset_by_stage[int(r["scene"]), stage] >= 0
            for stage in STAGES
        )

        if int(r["common_eligible"]) != int(common):
            raise ValueError(
                "Incorrect common-stage eligibility"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--runs", type=Path, nargs="+", default=RUNS
    )

    parser.add_argument(
        "--layouts", type=int, nargs="+", default=[971501]
    )

    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=900)

    args = parser.parse_args()

    if args.episodes <= 0 or args.horizon < FOLLOWUP:
        parser.error(
            "Use positive episode count and at least 300 actions"
        )

    if (
        len(set(args.layouts)) != len(args.layouts)
        or len({p.name for p in args.runs}) != len(args.runs)
    ):
        parser.error("Use distinct layouts and policy names")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    raw = ROOT / "position_study/model_random/stage_noise_v1"
    raw.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)
    hashes = {}
    victims = {}

    expected = {
        (*c, i)
        for c in CASES
        for i in range(args.episodes)
    }

    for run in args.runs:
        actor, cfg = load_actor(run, "cpu")

        if cfg.n_agents != 4:
            raise ValueError("Expected four robots")

        digest = sha(run / "policy.pt")

        for layout in args.layouts:
            path = raw / (
                f"{run.name}_{digest[:12]}"
                f"_layout{layout}_n{args.episodes}"
                f"_h{args.horizon}.csv"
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
                        actor, layout,
                        args.episodes, args.horizon
                    )
                ]

            keys = {
                (
                    r["stage"],
                    int(r["angle_deg"]),
                    int(r["block"]),
                    int(r["scene"])
                )
                for r in rows
            }

            if keys != expected or len(rows) != len(expected):
                raise ValueError(
                    f"Incomplete batch: {path}"
                )

            validate_batch(rows, args.horizon)

            for r in rows:
                if (
                    r["policy"] != run.name
                    or r["checkpoint_sha256"] != digest
                    or int(r["layout"]) != layout
                    or int(r["horizon"]) != args.horizon
                ):
                    raise ValueError(f"Cache mismatch: {path}")

                if hashes.setdefault(
                    layout, r["start_hash"]
                ) != r["start_hash"]:
                    raise ValueError("Unmatched layouts")

                if victims.setdefault(
                    (layout, int(r["scene"])),
                    int(r["victim"])
                ) != int(r["victim"]):
                    raise ValueError("Unmatched victims")

                key = (
                    run.name,
                    r["stage"],
                    int(r["angle_deg"]),
                    int(r["block"])
                )

                grouped[key].append(r)

            if not path.exists():
                with TemporaryDirectory(dir=raw) as tmp:
                    staged = Path(tmp) / "episodes.csv"
                    write_csv(staged, rows)
                    staged.replace(path)

            print(
                f"{run.name} layout {layout} complete",
                flush=True
            )

    summary = [
        dict(
            policy=p,
            stage=s,
            angle_deg=a,
            block=b,
            **summarize(rows, args.horizon)
        )
        for (p, s, a, b), rows in sorted(grouped.items())
    ]

    total = sum(r["episodes"] for r in summary)

    out = (
        ROOT
        / "results/model_random/stage_noise"
        / f"stage_{total}_episodes"
    )

    out.mkdir(parents=True, exist_ok=True)

    write_csv(out / "summary.csv", summary)

    print(
        f"Completed {total} rollouts. Results: {out}"
    )


if __name__ == "__main__":
    main()
