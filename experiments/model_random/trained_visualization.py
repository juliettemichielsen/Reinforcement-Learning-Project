
"""Replay angular benchmark scenes and save matched GIF demonstrations."""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D

from tensordict.nn import InteractionType, set_interaction_type
from torchrl.envs import RewardSum, TransformedEnv

from experiments.database import run as dbrun
from experiments.model_random.database_noise import AngularOpen
from transport.database import SCENARIOS, make_env, read_manifest
from transport.train import make_policy


ROOT = Path("results/model_random/training")

STAGES = {
    "healthy": "step:0",
    "approach": "step:0",
    "contact": "contact",
    "transport50": "progress:0.5"
}


# ============================================================
# 1. LOAD RECORDED BENCHMARK OUTCOME
# ============================================================

def expected(who, row, a):

    folder = "legacy_baseline" if who == "baseline" else "full"
    benchmark = a.benchmark or ROOT / folder / "episodes.csv"

    with benchmark.open(newline="") as f:

        rows = [
            r for r in csv.DictReader(f)
            if r["who"] == who
            and r["id"] == row["id"]
            and int(r["episode"]) == a.episode
            and r["stage"] == a.stage
            and int(r["angle"]) == a.angle
            and int(r["hold"]) == a.hold
        ]

    if len(rows) != 1:
        raise ValueError(
            f"Expected one benchmark row for {who} in {benchmark}, found {len(rows)}"
        )

    return rows[0]


# ============================================================
# 2. DETERMINISTIC POLICY REPLAY
# ============================================================

def replay(who, row, a):

    cfg = dbrun.load_config(who)

    extra = (
        {"obs_faults": True}
        if getattr(cfg, "obs_faults", False)
        else {}
    )

    cfg = argparse.Namespace(
        **{**vars(cfg), "n_agents": 4}
    )

    def factory():
        return AngularOpen(
            probability=float(a.angle > 0),
            angle=a.angle,
            hold=a.hold,
            start=STAGES[a.stage]
        )

    # Preserve the original 50-scene evaluation batch.
    with patch.dict(SCENARIOS, {"open": factory}):

        env = make_env(
            row,
            num_envs=50,
            device="cpu",
            torchrl=True,
            **extra
        )

    env = TransformedEnv(
        env,
        RewardSum(
            in_keys=[env.reward_key],
            out_keys=[("agents", "episode_reward")]
        )
    )

    net = make_policy(
        env,
        cfg,
        torch.device("cpu")
    )

    net.load_state_dict(
        torch.load(
            Path("runs") / who / "policy.pt",
            map_location="cpu"
        )
    )

    sc = env.base_env._env.scenario
    state = env.reset()

    pkg = sc.packages[0]

    i = a.episode
    victim = int(sc.victim[i])

    radius = float(sc.agent_radius)

    crate = (
        float(sc.package_length),
        float(sc.package_width)
    )

    goal = (
        pkg.goal.state.pos[i]
        .detach().cpu().numpy().copy()
    )

    goal_radius = float(pkg.goal.shape.radius)

    frames = []
    delivered = 0

    def snap(t):

        onset = int(sc.first[i])
        elapsed = t - 1 - onset

        active = (
            a.angle > 0
            and onset >= 0
            and 0 <= elapsed < 75
        )

        pos = np.stack([
            r.state.pos[i].detach().cpu().numpy().copy()
            for r in sc.world.agents
        ])

        force = np.zeros(2)
        intended = np.zeros(2)
        angle = 0.

        if active:

            angle = float(
                sc.angles[i, elapsed // a.hold]
            )

            force = (
                sc.world.agents[victim].action.u[i]
                .detach().cpu().numpy().copy()
            )

            c = np.cos(angle)
            s = np.sin(angle)

            # Inverse rotation recovers the pre-rotation force.
            intended = np.array([
                c * force[0] + s * force[1],
                -s * force[0] + c * force[1]
            ])

        return dict(
            t=t,
            pos=pos,
            crate_pos=(
                pkg.state.pos[i]
                .detach().cpu().numpy().copy()
            ),
            rot=float(pkg.state.rot[i].reshape(-1)[0]),
            onset=onset,
            active=active,
            angle=np.degrees(angle),
            force=force,
            intended=intended,
            delivered=delivered
        )

    try:

        frames.append(snap(0))

        for t in range(1, 301):

            with torch.no_grad(), set_interaction_type(
                InteractionType.DETERMINISTIC
            ):
                state = env.step(net(state))["next"]

            if bool(pkg.on_goal[i]):
                delivered = t

            frames.append(snap(t))

            if delivered:
                break

    finally:
        env.close()

    # Validate against the original CSV benchmark.
    ref = expected(who, row, a)

    onset = frames[-1]["onset"]

    actual = (
        int(delivered > 0),
        delivered or 300,
        int(0 <= onset < (delivered or 300))
    )

    recorded = (
        int(ref["delivered"]),
        int(ref["capped_time"]),
        int(ref["eligible"])
    )

    if (
        actual != recorded
        or (
            actual[2]
            and onset != int(ref["angular_onset"])
        )
    ):
        raise RuntimeError(
            f"{who}: replay {actual}, onset {onset}; "
            f"benchmark {recorded}, onset {ref['angular_onset']}. "
            "Check code/checkpoint versions."
        )

    print(
        f"{who}: verified replay, "
        f"delivery={delivered or 'timeout'}, "
        f"onset={onset}",
        flush=True
    )

    return dict(
        who=who,
        victim=victim,
        radius=radius,
        crate=crate,
        goal=goal,
        goal_radius=goal_radius,
        frames=frames,
        delivered=delivered
    )


# ============================================================
# 3. ANIMATION
# ============================================================

def render(traces, a, output):
    """Render matched policy replays without changing VMAS physics."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    blue = "#2462b9"
    orange = "#ed971c"
    red = "#d9534f"
    green = "#2e9e44"

    labels = {
        "baseline": "Legacy baseline",
        "control": "Control",
        "jitter": "Jitter-trained",
        "persistent": "Persistent-trained",
    }

    n = len(traces)
    cols = 3 if a.benchmark and n == 3 else min(n, 2)
    rows = (n + cols - 1) // cols
    height = 5.6 * rows + .55

    fig, grid = plt.subplots(
        rows, cols,
        figsize=(5.7 * cols, height),
        squeeze=False,
        facecolor="white"
    )

    axes = grid.ravel()
    end = max(tr["frames"][-1]["t"] for tr in traces)
    times = sorted(set(range(0, end + 1, a.stride)) | {end})
    if a.benchmark:
        onsets = {tr["frames"][-1]["onset"] for tr in traces}
        # Show the first affected action even when it falls between sampled frames.
        times = sorted(set(times) | {t + 1 for t in onsets if 0 <= t < end})
        times = [0] * (a.fps // 2) + times + [end] * a.fps

    # Shared camera across all policies and frames.
    points = np.vstack([
        p for tr in traces for p in [
            tr["goal"][None, :],
            np.stack([f["crate_pos"] for f in tr["frames"]]),
            np.concatenate([f["pos"] for f in tr["frames"]])
        ]
    ])

    lower, upper = points.min(axis=0), points.max(axis=0)
    if a.distance_guide:
        padding = max(
            .24,  # force arrow length
            *(float(np.linalg.norm(tr["crate"])) / 2 for tr in traces),
            *(tr["goal_radius"] for tr in traces),
            *(2 * tr["radius"] for tr in traces),
        ) + .045
        lower -= padding
        upper += padding
    else:
        center = (lower + upper) / 2
        half = max(.70, np.ptp(points, axis=0).max() / 2 + .32)
        lower, upper = center - half, center + half
    xlim = (lower[0], upper[0])
    ylim = (lower[1], upper[1])

    fig.suptitle(
        "Angular-noise recovery",
        fontsize=16,
        fontweight="bold",
        y=1 - .09 / height
    )

    stage = {"contact": "First crate contact", "transport50": "50% progress"}.get(a.stage, a.stage.title())
    caption = f"{stage} · ±{a.angle}° · {a.hold}-action hold · layout {a.layout} · scene {a.episode}"
    if a.benchmark:
        caption += f" · training seed {a.seed}"
    fig.text(
        .5, 1 - .48 / height,
        caption,
        ha="center", fontsize=10, color="#475569"
    )

    fig.subplots_adjust(
        left=.045, right=.955,
        bottom=(1.23 if a.distance_guide else .85) / height,
        top=1 - 1.3 / height,
        wspace=.09, hspace=.24
    )

    legend = [
        Line2D([], [], marker="o", color=blue,
               linestyle="None", label="Robot"),
        Line2D([], [], marker="o", color=orange,
               linestyle="None", label="Active fault"),
        Line2D([], [], marker="s", color=red,
               linestyle="None", label="Crate"),
        Line2D([], [], marker="o", color=green,
               linestyle="None", label="Goal"),
        Line2D([], [], color="#64748b", ls="--",
               label="Pre-rotation force"),
        Line2D([], [], color=orange, lw=2,
               label="Applied force"),
    ]

    if a.distance_guide:
        legend.insert(4, Line2D([], [], color="#147d79", ls=":", lw=2, label="Crate-to-goal distance"))

    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(.5, .24 / height),
        ncol=3, frameon=False, fontsize=9
    )

    fig.text(
        .5, .11 / height,
        ("Distances between centers in simulator units. Robot symbols enlarged 2×."
         if a.distance_guide else "Robot symbols enlarged 2× for clarity; physics unchanged."),
        ha="center", fontsize=9, color="#475569"
    )

    for ax in axes[n:]:
        ax.axis("off")

    def draw(t):
        for ax, tr in zip(axes, traces):
            ax.clear()
            f = tr["frames"][min(t, len(tr["frames"]) - 1)]

            ax.set(
                xlim=xlim,
                ylim=ylim,
                aspect="equal"
            )

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_color("#cbd5e1")

            # Goal.
            ax.add_patch(Circle(
                tr["goal"], tr["goal_radius"],
                fc="#a9dfae", ec=green, lw=1.5,
                zorder=1
            ))

            # Crate trajectory.
            trail = np.array([
                q["crate_pos"]
                for q in tr["frames"][:f["t"] + 1]
            ])

            ax.plot(
                trail[:, 0], trail[:, 1],
                color="#94a3b8", lw=1.5,
                alpha=.65, zorder=2
            )

            if a.distance_guide:
                crate, goal = f["crate_pos"], tr["goal"]
                remaining = float(np.linalg.norm(crate - goal))
                initial = float(np.linalg.norm(tr["frames"][0]["crate_pos"] - goal))
                ax.plot(
                    [crate[0], goal[0]], [crate[1], goal[1]],
                    color="#147d79", ls=":", lw=2.5, zorder=2.5,
                )
                ax.annotate(
                    f"Crate to goal: {remaining:.2f}  |  Start: {initial:.2f}",
                    xy=(.5, 0), xycoords="axes fraction", xytext=(0, -11),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=10, fontweight="bold", color="#115e59",
                )

            # Crate, including its actual rotation.
            x, y = f["crate_pos"]
            L, W = tr["crate"]

            rect = Rectangle(
                (x - L / 2, y - W / 2),
                L, W,
                fc=green if f["delivered"] else red,
                ec="#334155", lw=1.2, zorder=3
            )

            rect.set_transform(
                Affine2D().rotate_around(x, y, f["rot"])
                + ax.transData
            )

            ax.add_patch(rect)

            # Enlarged robot markers.
            for j, p in enumerate(f["pos"]):
                active = j == tr["victim"] and f["active"]

                ax.add_patch(Circle(
                    p, 2.0 * tr["radius"],
                    fc=orange if active else blue,
                    ec="white", lw=1.2, zorder=5
                ))

                ax.text(
                    *p, str(j + 1),
                    ha="center", va="center",
                    color="white", fontsize=9,
                    fontweight="bold", zorder=6
                )

            # Intended and applied force directions.
            if f["active"]:
                p = f["pos"][tr["victim"]]

                for v, color, style in [
                    (f["intended"], "#64748b", "--"),
                    (f["force"], orange, "-")
                ]:
                    norm = np.linalg.norm(v)

                    if norm > 1e-8:
                        q = p + .24 * v / norm

                        ax.add_patch(FancyArrowPatch(
                            p, q,
                            arrowstyle="-|>",
                            mutation_scale=15,
                            lw=2.4,
                            color=color,
                            linestyle=style,
                            zorder=8
                        ))

            # Episode status.
            if f["delivered"]:
                status = f"DELIVERED · {f['delivered']} actions"
                color = green

            elif f["t"] == 300:
                status = "DEADLINE MISSED"
                color = red

            elif f["active"]:
                status = f"FAULT ACTIVE · {f['angle']:+.1f}°"
                color = "#b45309"

            else:
                status = "No active angular fault"
                color = "#475569"

            if a.benchmark and f["onset"] >= 0:
                status += f"  |  Onset at action index {f['onset']}"

            key = (
                tr["who"].split("_")[1]
                if tr["who"].startswith("random_")
                else tr["who"]
            )

            ax.set_title(
                f"{labels.get(key, tr['who'])} | Action {f['t']:03d}",
                fontsize=12, fontweight="bold", pad=22
            )

            ax.text(
                .5, 1.015, status,
                transform=ax.transAxes,
                ha="center", va="bottom",
                color=color, fontsize=10,
                fontweight="bold"
            )

    anim = FuncAnimation(
        fig, draw, frames=times,
        repeat=True, interval=1000 / a.fps
    )

    anim.save(
        output,
        writer=PillowWriter(fps=a.fps),
        dpi=110
    )

    plt.close(fig)
    print("Saved", output)


# ============================================================
# 4. COMMAND-LINE INTERFACE
# ============================================================

def main():

    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument("--seed", type=int, default=201)

    p.add_argument(
        "--layout",
        type=int,
        choices=[4, 5],
        default=4
    )

    p.add_argument(
        "--episode",
        type=int,
        choices=range(50),
        default=0,
        metavar="0..49"
    )

    p.add_argument(
        "--stage",
        choices=STAGES,
        default="contact"
    )

    p.add_argument(
        "--angle",
        type=int,
        choices=[0, 45, 90],
        default=90
    )

    p.add_argument(
        "--hold",
        type=int,
        choices=[1, 15, 75],
        default=75
    )

    p.add_argument("--who", nargs="+")
    p.add_argument("--benchmark", type=Path, help="Episode CSV for a matched three-arm replay")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--distance-guide", action="store_true", help="Show the crate-to-goal distance on a tighter shared camera")
    p.add_argument("--out", type=Path)

    a = p.parse_args()

    if (
        (a.stage == "healthy") != (a.angle == 0)
        or (a.angle == 0 and a.hold != 1)
    ):
        p.error(
            "For nominal replay use "
            "--stage healthy --angle 0 --hold 1"
        )

    if a.stride < 1 or a.fps < 1:
        p.error("stride and fps must be positive")

    if a.threads is not None:

        if a.threads < 1:
            p.error("threads must be positive")

        torch.set_num_threads(a.threads)

    who = a.who or [
        f"random_{arm}_s{a.seed}"
        for arm in ("control", "jitter", "persistent")
    ]
    if a.who is None and a.benchmark is None:
        who.insert(0, "baseline")

    rows = read_manifest(
        dbrun.MANIFEST,
        split="test",
        env="open",
        robots=4,
        faults="healthy",
        noise="action=0.00;state=0.00",
        seed=a.layout
    )

    if len(rows) != 1:
        raise ValueError(
            "Expected one clean test manifest row"
        )

    traces = [
        replay(w, rows[0], a)
        for w in who
    ]

    # Ensure matched layouts and affected robot identities.
    ref = traces[0]

    for tr in traces[1:]:

        assert tr["victim"] == ref["victim"]

        for key in ("pos", "crate_pos"):

            np.testing.assert_allclose(
                tr["frames"][0][key],
                ref["frames"][0][key],
                atol=1e-6,
                rtol=0
            )

        np.testing.assert_allclose(
            tr["goal"],
            ref["goal"],
            atol=1e-6,
            rtol=0
        )

    output = a.out or ROOT / "visualizations" / (
        f"{a.stage}_angle{a.angle}_hold{a.hold}_"
        f"s{a.seed}_l{a.layout}_scene{a.episode}.gif"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    render(traces, a, output)


if __name__ == "__main__":
    main()
