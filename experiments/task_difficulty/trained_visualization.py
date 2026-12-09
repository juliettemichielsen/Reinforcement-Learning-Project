
"""Matched visual replay of the trained mass experiment."""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle

from experiments.task_difficulty.trained_analysis import (
    ROOT, LAYOUTS, read, sha, write
)


HORIZON = 900
DURATION = 150
DEADLINE = 300

MASSES = (10, 30)

LABELS = (
    "Original baseline",
    "Fixed-mass MAPPO",
    "Variable-mass MAPPO"
)

ARMS = ("baseline", "fixed", "mass")

TITLES = {
    "single_150": "Verified fault: opposing drive",
    "gain_0.25": "Actuator degradation: 25% effectiveness"
}


# ============================================================
# 1. Retrieve previously evaluated episodes
# ============================================================

def archived(root, who, mass, a):

    digest = sha(Path("runs") / who / "policy.pt")

    path = root / "raw" / who / (
        f"m{mass}_l{a.layout}_n{a.episodes}_{digest}.csv"
    )

    rows = read(path)

    assert len(rows) == 7 * a.episodes, path

    return rows, digest


# ============================================================
# 2. Select matched scene using healthy controls
# ============================================================

def select_scene(root, a):

    rows, _ = archived(root, "baseline", 10, a)

    healthy = [
        r for r in rows
        if r["condition"] == "healthy"
    ]

    ordered = sorted(
        healthy,
        key=lambda r: (
            float(r["initial_distance"]),
            int(r["scene"])
        )
    )

    group = (
        ordered[:a.episodes // 2]
        if a.distance == "near"
        else ordered[a.episodes // 2:]
    )

    eligible = {
        int(r["scene"]) for r in group
    }

    names = (
        "baseline",
        f"db_fixed_s{a.seed}",
        f"db_mass_s{a.seed}"
    )

    # Retain scenes where every matched healthy
    # control successfully delivers.
    for mass in MASSES:

        for who in names:

            rows, _ = archived(root, who, mass, a)

            successful = {
                int(r["scene"])
                for r in rows
                if r["condition"] == "healthy"
                and int(r["delivery_step"]) <= HORIZON
            }

            eligible &= successful

    candidates = [
        r for r in group
        if int(r["scene"]) in eligible
    ]

    if not candidates:

        raise ValueError(
            "No commonly successful healthy scene."
        )

    print(
        f"Eligible healthy-delivery scenes: {len(candidates)}",
        flush=True
    )

    # Median initial distance among eligible scenes.
    return int(
        candidates[len(candidates) // 2]["scene"]
    )


# ============================================================
# 3. Reproduce actual simulation trajectories
# ============================================================

def rollout(root, who, mass, a, scene):

    import torch

    from experiments.task_difficulty.mass_sweep import MassBranch
    from experiments.hint_ablation.evaluate import commands
    from transport.teacher_rollout import load_actor

    rows, digest = archived(root, who, mass, a)

    selected = {
        r["condition"]: r
        for r in rows
        if int(r["scene"]) == scene
    }

    assert len(selected) == 7

    record = selected[a.condition]
    healthy = selected["healthy"]

    actor, cfg = load_actor(
        Path("runs") / who,
        "cpu"
    )

    assert cfg.n_agents == 4
    assert not cfg.obs_faults
    assert not getattr(cfg, "fault_hint", None)

    with torch.no_grad():

        batch = MassBranch(
            a.layout,
            mass,
            a.episodes,
            HORIZON
        )

        try:

            signature = batch.fingerprint()

            for r in (record, healthy):

                assert r["start_hash"] == signature
                assert r["checkpoint_sha256"] == digest
                assert r["policy"] == who
                assert int(r["mass"]) == mass

            victims = torch.randint(
                4,
                (a.episodes,),
                generator=torch.Generator().manual_seed(
                    a.layout + 1
                )
            )

            indices = torch.arange(a.episodes)

            sc = batch.env.scenario
            pkg = batch.crate

            dims = (
                sc.package_length,
                sc.package_width,
                sc.agent_radius,
                pkg.goal.shape.radius
            )

            def snapshot():

                return (
                    [
                        robot.state.pos[scene].tolist()
                        for robot in batch.env.agents
                    ],
                    pkg.state.pos[scene].tolist(),
                    math.degrees(
                        float(
                            pkg.state.rot[scene].reshape(-1)[0]
                        )
                    ),
                    pkg.goal.state.pos[scene].tolist()
                )

            if a.condition == "single_150":

                sc.faulty[indices, victims] = True

            frames = [snapshot()]

            for step in range(HORIZON):

                if step == DURATION:

                    sc.faulty.zero_()

                action = commands(actor, batch)

                if (
                    a.condition == "gain_0.25"
                    and step < DURATION
                ):

                    action = action.clone()
                    action[indices, victims] *= 0.25

                batch.step(action, step)

                frames.append(snapshot())

                if int(batch.time[scene]) <= HORIZON:

                    break

            delivery = int(batch.time[scene])

            # Verify against the completed replay experiment.
            assert delivery == int(record["delivery_step"]), (
                who, mass, delivery, record
            )

            victim = int(victims[scene])

        finally:

            # Compatibility with different VMAS versions.
            if hasattr(batch.env, "close"):

                batch.env.close()

    clean = int(healthy["delivery_step"])

    meta = dict(
        policy=who,
        mass=mass,
        condition=a.condition,
        layout=a.layout,
        scene=scene,
        distance_group=a.distance,
        victim=1 + victim,
        initial_distance=float(record["initial_distance"]),
        delivery_step=delivery,
        healthy_delivery_step=clean,
        capped_fault_delay=(
            min(delivery, HORIZON)
            - min(clean, HORIZON)
        ),
        start_hash=signature,
        checkpoint_sha256=digest
    )

    print(
        f"Verified {who}, mass={mass}: delivery={delivery}",
        flush=True
    )

    return frames, dims, victim, meta


# ============================================================
# 4. Improved visualization: zoom, larger robots and trails
# ============================================================

def render(results, summary, a, scene, out):

    # --------------------------------------------------------
    # Shared camera fitted to all six recorded trajectories.
    # --------------------------------------------------------

    xs, ys = [], []

    for frames, dims, _, _ in results:

        L, W, radius, goal_radius = dims

        margin = max(
            math.hypot(L, W) / 2,
            radius,
            goal_radius
        )

        for robots, crate, _, goal in frames:

            for px, py in [*robots, crate, goal]:

                xs.extend((px - margin, px + margin))
                ys.extend((py - margin, py + margin))

    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2

    span = 1.14 * max(
        max(xs) - min(xs),
        max(ys) - min(ys),
        0.3
    )

    xlim = (
        cx - span / 2,
        cx + span / 2
    )

    ylim = (
        cy - span / 2,
        cy + span / 2
    )

    # --------------------------------------------------------
    # Larger six-panel figure
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2, 3,
        figsize=(12, 10.4),
        facecolor="#f5f7fa"
    )

    fig.subplots_adjust(
        left=0.035,
        right=0.965,
        top=0.83,
        bottom=0.14,
        wspace=0.12,
        hspace=0.40
    )

    fig.suptitle(
        TITLES[a.condition] + " | Matched crate transport",
        fontsize=17,
        fontweight="bold",
        y=0.975
    )

    clock = fig.text(
        0.5, 0.925, "",
        ha="center",
        fontsize=11
    )

    fig.text(
        0.5, 0.084,
        "Blue: operating robot | Red: active fault "
        "| Orange ring: affected robot "
        "| Brown: crate path | Green: goal",
        ha="center",
        fontsize=9
    )

    fig.text(
        0.5, 0.052,
        f"Layout {a.layout}, scene {scene}, "
        f"seed {a.seed}, {a.distance}; healthy controls delivered. "
        "Panel statistics summarize all matched layouts.",
        ha="center",
        fontsize=9
    )

    fig.text(
        0.5, 0.025,
        "Robot markers enlarged for visibility; "
        "centers and crate geometry preserved. "
        "Frozen at first delivery. Deadline: 300; cap: 900.",
        ha="center",
        fontsize=8.5
    )

    def draw(t):

        phase = (
            "FAULT ACTIVE"
            if t < DURATION
            else "FAULT RESTORED"
        )

        deadline = (
            "deadline elapsed"
            if t >= DEADLINE
            else "before deadline"
        )

        clock.set_text(
            f"Action {t:03d} / {HORIZON}"
            f" | {phase} | {deadline}"
        )

        clock.set_color(
            "#ba3b38"
            if t < DURATION
            else "#21664a"
        )

        for j, (ax, result) in enumerate(
            zip(axes.flat, results)
        ):

            frames, dims, victim, meta = result

            L, W, radius, goal_radius = dims

            k = min(t, len(frames) - 1)

            robots, (x, y), angle, goal = frames[k]

            delivery = meta["delivery_step"]
            done = delivery <= t

            ax.clear()

            ax.set(
                xlim=xlim,
                ylim=ylim,
                aspect="equal"
            )

            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor("#ffffff")

            # ------------------------------------------------
            # Goal
            # ------------------------------------------------

            ax.add_patch(
                Circle(
                    goal,
                    goal_radius,
                    facecolor="#d9f0dc",
                    edgecolor="#2b9258",
                    lw=1.7
                )
            )

            ax.text(
                *goal,
                "G",
                ha="center",
                va="center",
                color="#257344",
                fontsize=9
            )

            # ------------------------------------------------
            # Crate trajectory
            # ------------------------------------------------

            path = [
                f[1] for f in frames[:k + 1:5]
            ] + [[x, y]]

            ax.plot(
                *zip(*path),
                color="#9c683d",
                lw=1.8,
                alpha=0.7
            )

            # ------------------------------------------------
            # Robot motion trails: last 60 actions
            # ------------------------------------------------

            for i, pos in enumerate(robots):

                trail = [
                    f[0][i]
                    for f in frames[
                        max(0, k - 60):k + 1:4
                    ]
                ]

                trail.append(pos)

                ax.plot(
                    *zip(*trail),
                    color=(
                        "#e38b27"
                        if i == victim
                        else "#487bb7"
                    ),
                    lw=1.5,
                    alpha=0.38,
                    zorder=2
                )

            # ------------------------------------------------
            # Crate: true dimensions and rotation
            # ------------------------------------------------

            ax.add_patch(
                Rectangle(
                    (x - L / 2, y - W / 2),
                    L,
                    W,
                    angle=angle,
                    rotation_point="center",
                    facecolor="#a46b39",
                    edgecolor="#6b4528",
                    lw=1.2,
                    zorder=3
                )
            )

            # ------------------------------------------------
            # Larger robot markers
            #
            # This affects visualization only.
            # Physical robot radii remain unchanged.
            # ------------------------------------------------

            marker_radius = max(
                radius,
                0.035 * span
            )

            for i, pos in enumerate(robots):

                active = (
                    i == victim
                    and not done
                    and t < DURATION
                )

                ax.add_patch(
                    Circle(
                        pos,
                        marker_radius,
                        facecolor=(
                            "#d84c4c"
                            if active
                            else "#487bb7"
                        ),
                        edgecolor=(
                            "#ee9b35"
                            if i == victim
                            else "#284a71"
                        ),
                        lw=2 if i == victim else 1,
                        zorder=4
                    )
                )

                ax.text(
                    *pos,
                    str(i + 1),
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    zorder=5
                )

            # ------------------------------------------------
            # Delivery status
            # ------------------------------------------------

            if done:

                status = f"Delivered at {delivery}" + (
                    " (on time)"
                    if delivery <= DEADLINE
                    else " (late)"
                )

                color = (
                    "#257344"
                    if delivery <= DEADLINE
                    else "#a66a19"
                )

            elif t == HORIZON:

                status = "Not delivered by 900"
                color = "#ba3b38"

            else:

                remaining = math.hypot(
                    goal[0] - x,
                    goal[1] - y
                )

                status = (
                    f"Remaining distance: {remaining:.2f}"
                )

                color = "#34465c"

            arm = ARMS[j % 3]

            s = summary[
                arm,
                meta["mass"],
                a.condition,
                "all"
            ]

            ax.set_title(
                f"Mass {meta['mass']} | {LABELS[j % 3]}",
                fontsize=11,
                fontweight="bold",
                y=1.10,
                pad=0
            )

            ax.text(
                0.5,
                1.015,
                status,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=9,
                color=color
            )

            # Aggregate experimental statistics.
            ax.text(
                0.5,
                -0.045,
                f"By 300: {float(s['success_300_pct']):.1f}%"
                f" | By 900: {float(s['success_horizon_pct']):.1f}%",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=10
            )

            ax.text(
                0.5,
                -0.105,
                f"Mean fault delay: "
                f"{float(s['fault_delay']):+.1f} actions",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9
            )

    # --------------------------------------------------------
    # Smoother animation and final-state image
    # --------------------------------------------------------

    timeline = list(
        range(0, HORIZON + 1, 10)
    )

    timeline += [HORIZON] * 8

    animation = FuncAnimation(
        fig,
        draw,
        frames=timeline,
        repeat=False,
        cache_frame_data=False
    )

    animation.save(
        out.with_suffix(".gif"),
        writer=PillowWriter(fps=10),
        dpi=100
    )

    draw(HORIZON)

    fig.savefig(
        out.with_suffix(".png"),
        dpi=130,
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)


# ============================================================
# 5. Main execution
# ============================================================

def main():

    p = argparse.ArgumentParser(
        description=__doc__
    )

    p.add_argument(
        "--condition",
        required=True,
        choices=TITLES
    )

    p.add_argument(
        "--seed",
        type=int,
        default=201,
        choices=range(201, 206)
    )

    p.add_argument(
        "--layout",
        type=int,
        default=LAYOUTS[0],
        choices=LAYOUTS
    )

    p.add_argument(
        "--distance",
        choices=("near", "far"),
        default="near"
    )

    p.add_argument(
        "--episodes",
        type=int,
        default=200
    )

    a = p.parse_args()

    assert a.episodes >= 2

    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    root = ROOT / f"replay_n{a.episodes}"

    scene = select_scene(root, a)

    print(
        f"Selected {a.distance} scene {scene} "
        "by initial distance among commonly successful "
        "healthy controls.",
        flush=True
    )

    names = (
        "baseline",
        f"db_fixed_s{a.seed}",
        f"db_mass_s{a.seed}"
    )

    summary = {
        (
            r["arm"],
            int(r["mass"]),
            r["condition"],
            r["distance"]
        ): r
        for r in read(root / "arm_summary.csv")
    }

    results = [
        rollout(root, who, mass, a, scene)
        for mass in MASSES
        for who in names
    ]

    # Check identical starting states and affected robots.
    assert all(
        r[0][0] == results[0][0][0]
        and r[2] == results[0][2]
        and r[3]["start_hash"]
        == results[0][3]["start_hash"]
        for r in results
    )

    folder = root / "visuals"

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    tag = a.condition.replace(".", "p")

    out = folder / (
        f"{tag}_m10_m30_{a.distance}"
        f"_s{a.seed}_l{a.layout}_scene{scene}"
    )

    render(
        results,
        summary,
        a,
        scene,
        out
    )

    write(
        out.with_suffix(".csv"),
        [r[3] for r in results]
    )

    print(
        f"Saved {out}.gif, .png and .csv"
    )


if __name__ == "__main__":

    main()
