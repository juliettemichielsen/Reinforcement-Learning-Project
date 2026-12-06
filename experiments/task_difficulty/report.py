
import argparse
import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = ("healthy", "single_75", "single_150", "double_75")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policies", nargs="+",
        default=["baseline", "type_side_s201"]
    )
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

    folder = Path("position_study/task_difficulty")
    groups = defaultdict(list)

    hashes = {}
    layouts = {}
    victims = {}
    batches = 0

    for policy in args.policies:
        for mass in args.masses:
            for layout in args.layouts:

                pattern = (
                    f"{policy}_*_layout{layout}_m{mass}"
                    f"_n{args.episodes}_h{args.horizon}.csv"
                )

                files = list(folder.glob(pattern))

                if len(files) != 1:
                    raise ValueError(
                        f"Expected one completed file for {pattern}"
                    )

                with files[0].open(newline="") as stream:
                    rows = list(csv.DictReader(stream))

                lookup = {
                    (r["condition"], int(r["scene"])): r
                    for r in rows
                }

                expected = {
                    (c, i)
                    for c in CONDITIONS
                    for i in range(args.episodes)
                }

                if len(rows) != len(expected) or set(lookup) != expected:
                    raise ValueError("Missing or duplicated episodes")

                for (condition, scene), row in lookup.items():

                    if (
                        row["policy"] != policy
                        or int(row["mass"]) != mass
                        or int(row["layout"]) != layout
                        or int(row["horizon"]) != args.horizon
                    ):
                        raise ValueError("Mismatched parameters")

                    if hashes.setdefault(
                        policy, row["checkpoint_sha256"]
                    ) != row["checkpoint_sha256"]:
                        raise ValueError("Mixed checkpoints")

                    if layouts.setdefault(
                        layout, row["start_hash"]
                    ) != row["start_hash"]:
                        raise ValueError("Mismatched layouts")

                    victim_pair = (
                        row["affected_first"],
                        row["affected_second"]
                    )

                    if victims.setdefault(
                        (layout, condition, scene), victim_pair
                    ) != victim_pair:
                        raise ValueError("Mismatched faulty robots")

                    time = int(row["delivery_step"])
                    healthy = int(
                        lookup["healthy", scene]["delivery_step"]
                    )

                    if not 1 <= time <= args.horizon + 1:
                        raise ValueError("Invalid delivery time")

                    groups[policy, mass, condition].append(
                        (time, healthy)
                    )

                batches += 1

    summary = []

    for (policy, mass, condition), pairs in groups.items():

        times, healthy = zip(*pairs)
        cap = args.horizon

        summary.append(dict(
            policy=policy,
            mass=mass,
            condition=condition,
            episodes=len(times),
            success_300_pct=100 * mean(t <= 300 for t in times),
            success_horizon_pct=100 * mean(t <= cap for t in times),
            capped_time=mean(min(t, cap) for t in times),
            fault_delay=mean(
                min(t, cap) - min(h, cap)
                for t, h in pairs
            )
        ))

    total_episodes = sum(len(v) for v in groups.values())

    out = Path("results/task_difficulty") / (
    f"mass_{total_episodes}_episodes"
    )

    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(summary[0])
        )
        writer.writeheader()
        writer.writerows(summary)

    fig, axes = plt.subplots(
        len(args.policies), 2,
        figsize=(11, 4 * len(args.policies)),
        squeeze=False,
        constrained_layout=True
    )

    for policy, (ax_success, ax_delay) in zip(args.policies, axes):

        for condition in CONDITIONS:

            rows = sorted(
                (
                    r for r in summary
                    if r["policy"] == policy
                    and r["condition"] == condition
                ),
                key=lambda r: r["mass"]
            )

            masses = [r["mass"] for r in rows]

            ax_success.plot(
                masses,
                [r["success_300_pct"] for r in rows],
                marker="o",
                label=condition
            )

            if condition != "healthy":
                ax_delay.plot(
                    masses,
                    [r["fault_delay"] for r in rows],
                    marker="o",
                    label=condition
                )

        ax_success.set(
            title=policy,
            xlabel="Crate mass",
            ylabel="Delivered by 300 (%)",
            ylim=(0, 100)
        )

        ax_delay.set(
            title=policy,
            xlabel="Crate mass",
            ylabel="Matched fault delay (actions)"
        )

        ax_delay.axhline(0, color="gray", linewidth=0.8)

        for ax in (ax_success, ax_delay):
            ax.legend()
            ax.grid(alpha=0.2)

    fig.savefig(out / "mass_curves.png", dpi=200)

    print(
        f"Verified {batches} batches, "
        f"{sum(len(v) for v in groups.values())} episodes"
    )

    print(out)


if __name__ == "__main__":
    main()
