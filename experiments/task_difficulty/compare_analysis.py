
import argparse
import csv
from pathlib import Path
from math import isclose

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("results/task_difficulty")
GAINS = (0.75, 0.5, 0.25)
CONDITIONS = ("healthy", "single_75", "single_150", "double_75")


def read_summary(path, field, total):

    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    data = {
        (r["policy"], int(r["mass"]), r[field]): r
        for r in rows
    }

    if (
        len(data) != len(rows)
        or sum(int(r["episodes"]) for r in rows) != total
    ):
        raise ValueError(f"Invalid episode count: {path}")

    return data


def write_csv(path, rows):

    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def compare(total):

    known = read_summary(
        ROOT / f"mass_{total}_episodes/summary.csv",
        "condition", total
    )

    unseen = read_summary(
        ROOT / f"unseen_actuator/mass_{total}_episodes/summary.csv",
        "gain", total
    )

    unseen = {
        (p, m, float(g)): r
        for (p, m, g), r in unseen.items()
    }

    pairs = sorted({(p, m) for p, m, _ in known})

    if set(known) != {
        (p, m, c) for p, m in pairs for c in CONDITIONS
    }:
        raise ValueError("Incomplete opposing-drive summary")

    if set(unseen) != {
        (p, m, g) for p, m in pairs for g in (1.0, *GAINS)
    }:
        raise ValueError("Incomplete actuator summary")

    out = ROOT / f"comparison_{total}_episodes"
    out.mkdir(parents=True, exist_ok=True)

    rows = []

    for p, m in pairs:

        h = known[p, m, "healthy"]
        u = unseen[p, m, 1.0]
        o = known[p, m, "single_150"]

        for field in (
            "episodes", "success_300_pct",
            "success_horizon_pct", "capped_time"
        ):
            if not isclose(
                float(h[field]), float(u[field]), abs_tol=1e-8
            ):
                raise ValueError(
                    f"Healthy controls differ: {p}, mass {m}"
                )

        for g in GAINS:

            a = unseen[p, m, g]

            if len({int(r["episodes"]) for r in (h, o, a)}) != 1:
                raise ValueError("Unequal sample counts")

            healthy = float(h["success_300_pct"])
            opposing = float(o["success_300_pct"])
            partial = float(a["success_300_pct"])

            od = float(o["fault_delay"])
            ad = float(a["fault_delay"])

            rows.append(dict(
                policy=p,
                mass=m,
                gain=g,
                episodes_per_condition=int(h["episodes"]),
                healthy_300=healthy,
                opposing_300=opposing,
                partial_300=partial,
                healthy_horizon=float(h["success_horizon_pct"]),
                opposing_horizon=float(o["success_horizon_pct"]),
                partial_horizon=float(a["success_horizon_pct"]),
                opposing_drop_300_pp=healthy - opposing,
                partial_drop_300_pp=healthy - partial,
                opposing_delay=od,
                partial_delay=ad,
                opposing_minus_partial_delay=od - ad
            ))

    write_csv(out / "comparison.csv", rows)

    # Generate comparative figures.

    policies = sorted({p for p, _ in pairs})

    fig, axes = plt.subplots(
        len(policies), 2,
        squeeze=False,
        figsize=(12, 4 * len(policies)),
        constrained_layout=True
    )

    for p, (success, delay) in zip(policies, axes):

        r = [
            x for x in rows
            if x["policy"] == p and x["gain"] == GAINS[0]
        ]

        masses = [x["mass"] for x in r]

        success.plot(
            masses, [x["healthy_300"] for x in r],
            "--", label="Healthy"
        )

        success.plot(
            masses, [x["opposing_300"] for x in r],
            "o-", label="Opposing drive"
        )

        delay.plot(
            masses, [x["opposing_delay"] for x in r],
            "o-", label="Opposing drive"
        )

        for g in GAINS:

            r = [
                x for x in rows
                if x["policy"] == p and x["gain"] == g
            ]

            label = f"Actuator {g:.0%} effective"

            success.plot(
                masses, [x["partial_300"] for x in r],
                "o-", label=label
            )

            delay.plot(
                masses, [x["partial_delay"] for x in r],
                "o-", label=label
            )

        success.set(
            title=p,
            xlabel="Crate mass",
            ylabel="Delivery by 300 (%)",
            ylim=(0, 100)
        )

        delay.set(
            title=p,
            xlabel="Crate mass",
            ylabel="Capped fault delay (actions)"
        )

        delay.axhline(0, color="gray", linewidth=0.8)

        for ax in (success, delay):
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)

    fig.savefig(out / "fault_comparison.png", dpi=200)
    plt.close(fig)

    # Generate Markdown report.

    lines = [
        f"# Fault comparison ({total:,} episodes per experiment)",
        "",
        "One opposing drive for 150 actions versus partial actuator "
        "degradation for 150 actions.",
        "",
        "## Severe actuator degradation (25% effectiveness)",
        "",
        "| Policy | Mass | Healthy | Opposing | Partial | Opposing delay | Partial delay |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]

    for r in rows:

        if r["gain"] == 0.25:
            lines.append(
                f"| {r['policy']} | {r['mass']} | "
                f"{r['healthy_300']:.2f}% | "
                f"{r['opposing_300']:.2f}% | "
                f"{r['partial_300']:.2f}% | "
                f"{r['opposing_delay']:.2f} | "
                f"{r['partial_delay']:.2f} |"
            )

    lines.extend([
        "",
        "![Success and fault delay](fault_comparison.png)",
        "",
        "The mechanisms have matched durations, not necessarily "
        "matched severity.",
        "",
        "Results describe the tested checkpoints and do not establish "
        "teacher-to-student transfer or formal guarantees."
    ])

    (out / "COMPARISON.md").write_text(
        "\n".join(lines) + "\n"
    )

    print(f"Created {out}")

    return rows


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes", type=int, nargs="+", default=[40000]
    )

    args = parser.parse_args()
    reports = {n: compare(n) for n in args.episodes}

    # Compare the independent 40K and 1M evaluation banks.

    if 40000 in reports and 1000000 in reports:

        key = lambda r: (r["policy"], r["mass"], r["gain"])

        first = {key(r): r for r in reports[40000]}
        second = {key(r): r for r in reports[1000000]}

        if first.keys() != second.keys():
            raise ValueError("Different experimental conditions")

        changes = []

        for k in first:

            a, b = first[k], second[k]

            changes.append(dict(
                policy=k[0],
                mass=k[1],
                gain=k[2],
                opposing_300_change_pp=(
                    b["opposing_300"] - a["opposing_300"]
                ),
                partial_300_change_pp=(
                    b["partial_300"] - a["partial_300"]
                ),
                opposing_delay_change=(
                    b["opposing_delay"] - a["opposing_delay"]
                ),
                partial_delay_change=(
                    b["partial_delay"] - a["partial_delay"]
                )
            ))

        write_csv(
            ROOT / "replication_40k_vs_1m.csv", changes
        )
