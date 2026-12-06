
import argparse
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from experiments.protocol import ROOT, write_csv
from experiments.task_difficulty.mass_sweep import MassBranch


POLICIES = ("baseline", "type_side_s201")
GAINS = (0.75, 0.5, 0.25)
KNOWN = ("healthy", "single_75", "single_150", "double_75")
UNSEEN = (1.0, *GAINS)

SPECS = {
    256: ([10], [831501], 32, 300),

    40000: (
        [10, 15, 20, 25, 30],
        [931501, 931519, 931537, 931553, 931571],
        200, 900
    ),

    1000000: (
        [10, 15, 20, 25, 30],
        range(940000, 940125),
        200, 900
    )
}


def load(folder, policy, layout, mass, n, horizon,
         signature, field, conditions):

    pattern = (
        f"{policy}_*_layout{layout}_m{mass}"
        f"_n{n}_h{horizon}.csv"
    )

    files = list(folder.glob(pattern))

    if len(files) != 1:
        raise ValueError(f"Expected one file: {folder / pattern}")

    with files[0].open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    key = lambda r: (
        int(r["scene"]),
        float(r[field]) if field == "gain" else r[field]
    )

    lookup = {key(r): r for r in rows}

    expected = {
        (i, c) for i in range(n) for c in conditions
    }

    if len(rows) != len(expected) or set(lookup) != expected:
        raise ValueError("Missing or duplicated episodes")

    for r in rows:

        if (
            r["start_hash"] != signature
            or r["policy"] != policy
            or int(r["layout"]) != layout
            or int(r["mass"]) != mass
            or int(r["horizon"]) != horizon
        ):
            raise ValueError("Layout or parameter mismatch")

    return lookup


def analyze(total):

    masses, layouts, n, horizon = SPECS[total]

    raw = ROOT / "position_study/task_difficulty"

    stats = defaultdict(lambda: [0, 0, 0, 0, 0, 0.0])

    labels = [
        "healthy",
        "opposing_150",
        *[f"gain_{g}" for g in GAINS]
    ]

    for layout in layouts:

        batch = MassBranch(layout, 10, n, horizon)

        signature = batch.fingerprint()
        distances = batch.current_distance().tolist()

        order = sorted(
            range(n),
            key=lambda i: (distances[i], i)
        )

        near = set(order[:n // 2])

        for policy in POLICIES:

            for mass in masses:

                known = load(
                    raw, policy, layout, mass, n,
                    horizon, signature, "condition", KNOWN
                )

                unseen = load(
                    raw / "unseen_actuator",
                    policy, layout, mass, n,
                    horizon, signature, "gain", UNSEEN
                )

                for i in range(n):

                    h = known[i, "healthy"]
                    o = known[i, "single_150"]
                    u = unseen[i, 1.0]

                    records = [
                        h, o, *[unseen[i, g] for g in GAINS]
                    ]

                    if h["delivery_step"] != u["delivery_step"]:
                        raise ValueError("Healthy delivery mismatch")

                    if any(
                        r["checkpoint_sha256"] != h["checkpoint_sha256"]
                        for r in records + [u]
                    ):
                        raise ValueError("Policy checkpoint mismatch")

                    if any(
                        r["victim"] != o["affected_first"]
                        for r in [u, *[unseen[i, g] for g in GAINS]]
                    ):
                        raise ValueError("Affected robot mismatch")

                    group = "near" if i in near else "far"

                    healthy = min(
                        int(h["delivery_step"]), horizon
                    )

                    for label, r in zip(labels, records, strict=True):

                        t = int(r["delivery_step"])

                        a = stats[policy, mass, group, label]

                        a[0] += 1
                        a[1] += t <= 300
                        a[2] += t <= horizon
                        a[3] += min(t, horizon)
                        a[4] += min(t, horizon) - healthy
                        a[5] += distances[i]

        print(f"Verified layout {layout}", flush=True)

    rows = []

    for (policy, mass, group, fault), a in sorted(stats.items()):

        count, s300, sh, time, delay, distance = a

        rows.append(dict(
            policy=policy,
            mass=mass,
            distance=group,
            condition=fault,
            episodes=count,
            mean_initial_distance=distance / count,
            success_300_pct=100 * s300 / count,
            success_horizon_pct=100 * sh / count,
            capped_time=time / count,
            fault_delay=delay / count
        ))

    out = (
        ROOT / "results/task_difficulty"
        / f"comparison_{total}_episodes"
    )

    out.mkdir(parents=True, exist_ok=True)

    write_csv(out / "distance_summary.csv", rows)

    index = {
        (r["policy"], r["mass"], r["distance"], r["condition"]): r
        for r in rows
    }

    effects = []

    for p in POLICIES:
        for m in masses:
            for fault in labels[1:]:

                near_row, far_row = (
                    index[p, m, group, fault]
                    for group in ("near", "far")
                )

                effects.append(dict(
                    policy=p,
                    mass=m,
                    condition=fault,
                    near_delay=near_row["fault_delay"],
                    far_delay=far_row["fault_delay"],
                    far_minus_near_delay=(
                        far_row["fault_delay"]
                        - near_row["fault_delay"]
                    ),
                    far_minus_near_success_pp=(
                        far_row["success_300_pct"]
                        - near_row["success_300_pct"]
                    )
                ))

    write_csv(out / "distance_effects.csv", effects)

    fig, axes = plt.subplots(
        len(POLICIES) * 2, 2,
        figsize=(12, 14),
        constrained_layout=True,
        squeeze=False
    )

    for (p, group), (success, delay) in zip(
        [(p, g) for p in POLICIES for g in ("near", "far")],
        axes
    ):

        for fault in labels:

            r = [index[p, m, group, fault] for m in masses]

            success.plot(
                masses,
                [x["success_300_pct"] for x in r],
                "o-", label=fault
            )

            if fault != "healthy":

                delay.plot(
                    masses,
                    [x["fault_delay"] for x in r],
                    "o-", label=fault
                )

        success.set(
            title=f"{p}: {group}",
            xlabel="Crate mass",
            ylabel="Delivery by 300 (%)",
            ylim=(0, 100)
        )

        delay.set(
            title=f"{p}: {group}",
            xlabel="Crate mass",
            ylabel="Fault delay (actions)"
        )

        delay.axhline(0, color="gray", linewidth=0.8)

        for ax in (success, delay):
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)

    fig.savefig(out / "distance_curves.png", dpi=180)
    plt.close(fig)

    print(f"Results saved in {out}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes", nargs="+", type=int,
        choices=SPECS, default=[40000]
    )

    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    for total in args.episodes:
        analyze(total)
