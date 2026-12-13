"""Render four successful fault-exposed benchmark replays per geometry."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.model_random import geometry_final_gifs as replays

ROOT = Path("results/model_random/geometry_noise/db_v2_test")
ARMS = ("reference", "control", "jitter", "persistent")
EVENTS = {"open": "progress:0.5", "doorway": "door_entry", "corner": "turn_entry"}
EVENT_LABELS = {"progress:0.5": "50% route progress", "door_entry": "Doorway entry", "turn_entry": "Turn entry"}
GEOMETRY_LABELS = {"open": "Open floor", "doorway": "Doorway", "corner": "Corner"}
MATCH_LEVELS = (
    (("train_seed", "id", "episode"), "Same training seed, mission and starting scene"),
    (("train_seed", "id"), "Same training seed and mission, different starting scenes"),
    (("train_seed",), "Same training seed, selected successful scene per policy"),
    ((), "Selected successful trial per policy"),
)


def choose_examples(records, event, policies, seeds):
    grouped = []
    seen = set()
    for r in records:
        if (r["event"] != event or r["angle"] != "90" or r["hold"] != "75"
                or r["noise"] != "action=0.00;state=0.00" or r["delivered"] != "1"
                or r["exposed"] != "1" or int(r["exposure_steps"]) <= 0
                or not 0 <= int(r["first_applied"]) < int(r["capped_time"])):
            continue
        key = r["who"], r["id"], r["episode"]
        seed = int(r["train_seed"])
        if key in seen or policies.get(r["who"]) != (r["arm"], seed):
            raise ValueError(f"Invalid or duplicate successful benchmark case: {key}")
        seen.add(key)
        grouped.append(r)

    def rank(r):
        return (int(r["exposure_steps"]) != 75, seeds.index(int(r["train_seed"])),
                r["id"], int(r["episode"]))

    grouped.sort(key=rank)
    for fields, label in MATCH_LEVELS:
        by_key = defaultdict(dict)
        for r in grouped:
            key = tuple(r[f] for f in fields)
            by_key[key].setdefault(r["arm"], r)
        complete = [tuple(arms[a] for a in ARMS) for arms in by_key.values() if set(arms) == set(ARMS)]
        if complete:
            def group_rank(rows):
                return (sum(int(r["exposure_steps"]) != 75 for r in rows),
                        tuple(rank(r) for r in rows))
            return min(complete, key=group_rank), label
    missing = [arm for arm in ARMS if arm not in {r["arm"] for r in grouped}]
    raise ValueError(f"{event}: no fault-exposed hold-75 delivery found for {', '.join(missing)}.")


def collect(folder, env, seeds, geo, threads=None):
    event = EVENTS[env]
    protocol = json.loads((folder / "protocol.json").read_text())
    if (protocol["env"], protocol["split"], protocol["device"], protocol["episodes"]) != (
            env, "test", "cpu", 5):
        raise ValueError(f"{env}: use the original five-scene DB-v2 evaluation.")
    if 90 not in protocol["angles"] or 75 not in protocol["holds"]:
        raise ValueError(f"{env}: missing hold-75 evaluation at the ±90° bound.")
    manifest = Path(protocol["manifest"])
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != replays.DB_V2_MANIFEST_SHA256:
        raise ValueError("The evaluation must use the corrected DB-v2 manifest.")
    policies = {
        who: (arm, seed)
        for seed in seeds
        for arm, who, _ in replays.case_specs(env, seed, db_v2=True)[0]
    }
    if set(protocol["who"]) != set(policies):
        raise ValueError(f"{env}: unexpected DB-v2 evaluation policy bank.")
    records = replays.read(folder / "episodes.csv")
    if len(records) != replays.DB_V2_COUNTS[env] or not (folder / "summary.csv").is_file():
        raise ValueError(f"{env}: the evaluation is incomplete.")

    chosen, match_label = choose_examples(records, event, policies, seeds)
    geo.torch.set_num_threads(threads or protocol["threads"])
    scenes = defaultdict(list)
    for r in chosen:
        scenes[r["id"], int(r["episode"])].append(r)

    panels = {}
    outcomes = {}
    for (mission, scene), group in scenes.items():
        rows = geo.read_manifest(manifest, id=mission, env=env, split="test", robots=4, faults="healthy")
        if len(rows) != 1 or any(
            any(r[key] != value for key, value in rows[0].items()) for r in group
        ):
            raise ValueError(f"{env}: benchmark mission metadata does not match the manifest.")
        specs = [(r["arm"], r["who"], 75) for r in group]
        index = {(r["who"], 75, mission, scene): r for r in group}
        traces, results = replays.replay_all(protocol, rows[0], scene, event, specs, index, geo)
        for result in results:
            arm = result["arm"]
            trace = traces[result["who"], 75]
            if not trace["frames"][-1]["delivered"]:
                raise RuntimeError(f"{env}: {arm} trace did not end at delivery.")
            panels[arm] = trace
            result.update(
                selection="successful delivery after angular fault onset",
                scene_relationship=match_label,
            )
            outcomes[arm] = result

    return [panels[arm] for arm in ARMS], [outcomes[arm] for arm in ARMS], match_label


def render(out, env, traces, match_label, stride, fps, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
    from matplotlib.transforms import Affine2D

    ink, muted, blue, red, green, orange = (
        "#172a3a", "#476078", "#2563a9", "#dc5254", "#268457", "#d97706"
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 10.1), facecolor="white")
    fig.subplots_adjust(left=.07, right=.93, bottom=.15, top=.80, wspace=.13, hspace=.31)
    fig.suptitle(f"{GEOMETRY_LABELS[env]} | Four deliveries after fault onset",
                 y=.97, fontsize=18, fontweight="bold", color=ink)
    fig.text(.5, .93, f"{EVENT_LABELS[EVENTS[env]]}  ·  ±90° angular noise  ·  Hold 75 actions",
             ha="center", fontsize=11, color=ink)
    panel_records = [tr["record"] for tr in traces]
    shared_scene = len({(r["id"], r["train_seed"], r["episode"]) for r in panel_records}) == 1
    if shared_scene:
        r = panel_records[0]
        fig.text(.5, .895, f"Matched scene · training seed {r['train_seed']} · layout seed {r['seed']} · scene {r['episode']}",
                 ha="center", fontsize=10, color=muted)
        geometry = r["geometry"].replace(";", " · ")
        if geometry:
            fig.text(.5, .873, geometry, ha="center", fontsize=9, color=muted)
    else:
        fig.text(.5, .895, match_label, ha="center", fontsize=10, color=muted)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=blue, ls="None", label="Robot"),
            Line2D([], [], marker="o", color=orange, ls="None", label="Active fault"),
            Line2D([], [], marker="s", color=red, ls="None", label="Crate"),
            Line2D([], [], marker="o", color=green, ls="None", label="Goal"),
            Line2D([], [], color=muted, ls="--", label="Force before rotation"),
            Line2D([], [], color=orange, label="Applied force"),
        ],
        loc="lower center", bbox_to_anchor=(.5, .048), ncol=3, frameon=False, fontsize=9,
    )
    fig.text(.5, .036, "Selected successful trials. See the held-out benchmark for delivery rates.",
             ha="center", fontsize=9, color=muted)
    fig.text(.5, .016, "Robot markers enlarged for visibility. Arena walls, crate and goal are to scale.",
             ha="center", fontsize=8, color=muted)

    bounds = []
    for tr in traces:
        points = np.vstack([tr["goal"], *(frame["crate"] for frame in tr["frames"]),
                            *(frame["pos"] for frame in tr["frames"])])
        bounds.append((points.min(axis=0), points.max(axis=0)))
    same_mission = len({tr["record"]["id"] for tr in traces}) == 1
    if same_mission:
        shared = (np.min([a for a, _ in bounds], axis=0), np.max([b for _, b in bounds], axis=0))
        bounds = [shared] * len(traces)
    pad = max(.30, max(np.linalg.norm(tr["size"]) / 2 for tr in traces) + .09)
    half = max(.65, max(np.max(b - a) for a, b in bounds) / 2 + pad)
    centers = [(a + b) / 2 for a, b in bounds]
    end = max(tr["frames"][-1]["t"] for tr in traces)
    times = set(range(0, end + 1, stride)) | {end}
    for tr in traces:
        record = tr["record"]
        first = int(record["first_applied"]) + 1
        last = first + int(record["exposure_steps"]) - 1
        times.update(t for t in (first - 1, first, last, last + 1, tr["frames"][-1]["t"]) if 0 <= t <= end)
    ordered = [0] * (fps // 2) + sorted(times) + [end] * fps

    def draw(t):
        for ax, tr, center in zip(axes.ravel(), traces, centers):
            frame = tr["frames"][min(t, len(tr["frames"]) - 1)]
            record = tr["record"]
            done = bool(frame["delivered"])
            active = frame["active"] and not done
            ax.clear()
            ax.set(xlim=(center[0] - half, center[0] + half),
                   ylim=(center[1] - half, center[1] + half), aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#b5c3cd")

            for pos, radius in tr["walls"]:
                ax.add_patch(Circle(pos, radius, fc="#1c2630", ec="none", zorder=1))
            ax.add_patch(Circle(tr["goal"], tr["goal_radius"], fc="#b9e3c5", ec=green, lw=1.5, zorder=2))
            path = np.array([past["crate"] for past in tr["frames"][:frame["t"] + 1]])
            ax.plot(*path.T, color="#8093aa", lw=1.5, zorder=3)
            length, width = tr["size"]
            crate = Rectangle((-length / 2, -width / 2), length, width,
                              fc=green if done else red, ec=ink, lw=1.2, zorder=4)
            crate.set_transform(Affine2D().rotate(frame["rot"]).translate(*frame["crate"]) + ax.transData)
            ax.add_patch(crate)
            for robot, pos in enumerate(frame["pos"]):
                color = orange if active and robot == tr["victim"] else blue
                ax.add_patch(Circle(pos, 1.85 * tr["radius"], fc=color, ec="white", lw=1.2, zorder=5))
                ax.text(*pos, str(robot + 1), color="white", ha="center", va="center",
                        fontsize=8, weight="bold", zorder=6)
            if active:
                pos = frame["pos"][tr["victim"]]
                for vector, color, style in ((frame["before"], muted, "--"), (frame["after"], orange, "-")):
                    norm = np.linalg.norm(vector)
                    if norm > 1e-8:
                        ax.add_patch(FancyArrowPatch(pos, pos + .24 * vector / norm, arrowstyle="-|>",
                                                    mutation_scale=15, lw=2.2, color=color, ls=style, zorder=8))

            if done:
                status, color = f"DELIVERED at action {frame['delivered']}", green
            elif active:
                status, color = f"FAULT ACTIVE · {frame['angle']:+.0f}°", orange
            elif frame["t"] > int(record["first_applied"]):
                status, color = "After the angular fault", muted
            else:
                status, color = "Approaching fault milestone", muted

            ax.set_title(replays.NAMES[tr["arm"]], fontsize=13, fontweight="bold", color=ink, pad=20)
            ax.text(.5, 1.021, status, ha="center", va="bottom", transform=ax.transAxes,
                    color=color, fontsize=10, weight="bold")
            ax.text(.025, .028, f"Action {frame['t']:03d} · affected robot {tr['victim']+1}",
                    transform=ax.transAxes, color=ink, fontsize=8.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .92, "pad": 2}, zorder=10)
            if not shared_scene:
                ax.text(.5, -.055, f"Seed {record['train_seed']} · layout {record['seed']} · scene {record['episode']}",
                        transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color=muted)
        return []

    animation = FuncAnimation(fig, draw, frames=ordered, interval=1000 / fps, cache_frame_data=False)
    try:
        animation.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--envs", nargs="+", choices=EVENTS, default=["doorway", "corner", "open"])
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--dpi", type=int, default=96)
    args = parser.parse_args()
    if min(args.stride, args.fps, args.dpi) < 1 or (args.threads is not None and args.threads < 1):
        parser.error("Use positive stride, frame rate, DPI and thread count.")
    if len(set(args.envs)) != len(args.envs):
        parser.error("Specify each geometry only once.")

    from experiments.model_random import geometry_noise as geo

    out = args.out or args.root / "visualizations" / "four_policy_deliveries"
    out.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed, *(seed for seed in (0, 1, 2) if seed != args.seed)]
    all_cases = []
    for env in args.envs:
        traces, records, label = collect(args.root / env, env, seeds, geo, args.threads)
        filename = out / f"{env}_four_policy_delivery.gif"
        render(filename, env, traces, label, args.stride, args.fps, args.dpi)
        all_cases.extend(records)
        replays.write(out / f"{env}_four_policy_replay_cases.csv", records)
        print(f"Saved {filename} | {label}", flush=True)
    replays.write(out / "four_policy_replay_cases.csv", all_cases)


if __name__ == "__main__":
    main()
