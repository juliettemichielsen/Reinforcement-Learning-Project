
"""Angular-only diagnostics for the matched database benchmark."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

import matplotlib.pyplot as plt

ROOT = Path("results/model_random/training")
OUT = ROOT / "analysis"

ARMS = ("control", "jitter", "persistent")
STAGES = ("approach", "contact", "transport50", "goal80")
SEEDS = range(201, 206)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    full = read(ROOT / "full/summary.csv")
    legacy = read(ROOT / "legacy_baseline/summary.csv")

    assert len(full) == 750
    assert len(legacy) == 50

    for r in full:
        r["arm"] = r["who"].split("_")[1]
        r["train_seed"] = int(r["who"][-3:])

    for r in legacy:
        r["arm"] = "baseline"

    all_rows = legacy + full
    labels = ("baseline", *ARMS)

    # Descriptive comparison of stages with nonzero exposure.
    primary = [
        r for r in all_rows
        if int(r["angle"]) > 0
        and r["stage"] != "goal80"
    ]

    table = []
    exposure = []

    for arm in labels:
        rows = [
            r for r in primary
            if r["arm"] == arm
        ]

        table.append(dict(
            arm=arm,
            healthy_pct=mean(
                float(r["healthy_pct"]) for r in rows
            ),
            perturbed_pct=mean(
                float(r["success_pct"]) for r in rows
            ),
            success_loss_pp=mean(
                float(r["success_drop_pp"]) for r in rows
            ),
            capped_delay=mean(
                float(r["capped_delay"]) for r in rows
            )
        ))

        for stage in STAGES:
            rs = [
                r for r in all_rows
                if r["arm"] == arm
                and r["stage"] == stage
                and int(r["angle"]) > 0
            ]

            exposure.append(dict(
                arm=arm,
                stage=stage,
                exposure_pct=(
                    100 * sum(int(r["eligible"]) for r in rs)
                    / sum(int(r["episodes"]) for r in rs)
                )
            ))

    save("angular_primary.csv", table)
    save("stage_exposure.csv", exposure)

    # Paired training-seed contrasts.
    cells = defaultdict(list)

    for r in primary:
        if r["arm"] in ARMS:
            cells[r["arm"], r["train_seed"]].append(r)

    contrasts = []

    for arm in ARMS[1:]:
        for metric in (
            "success_pct",
            "success_drop_pp",
            "capped_delay"
        ):
            differences = [
                mean(
                    float(r[metric])
                    for r in cells[arm, s]
                )
                - mean(
                    float(r[metric])
                    for r in cells["control", s]
                )
                for s in SEEDS
            ]

            m = mean(differences)

            # Student's t critical value, df = 4.
            half = 2.776 * stdev(differences) / sqrt(5)

            contrasts.append(dict(
                arm=arm,
                metric=metric,
                training_seeds=5,
                treatment_minus_control=m,
                ci95_low=m-half,
                ci95_high=m+half
            ))

    save("angular_paired_primary.csv", contrasts)

    # Figure 1: nominal and perturbed delivery success.
    x = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        [i-.19 for i in x],
        [r["healthy_pct"] for r in table],
        .38,
        label="No angular disturbance"
    )

    ax.bar(
        [i+.19 for i in x],
        [r["perturbed_pct"] for r in table],
        .38,
        label="Approach/contact/transport50"
    )

    ax.set_xticks(x, labels)

    ax.set(
        ylabel="Delivery by action 300 (%)",
        ylim=(0, 100)
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        OUT / "nominal_vs_perturbed.png",
        dpi=180
    )

    plt.close(fig)

    # Figure 2: actual fault exposure by physical stage.
    fig, ax = plt.subplots(figsize=(9, 4.5))

    for arm in labels:
        values = [
            r["exposure_pct"]
            for r in exposure
            if r["arm"] == arm
        ]

        ax.plot(
            STAGES,
            values,
            "o-",
            label=arm
        )

    ax.set(
        ylabel="Fault onset before delivery or deadline (%)",
        ylim=(-3, 103)
    )

    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()

    fig.savefig(
        OUT / "stage_exposure.png",
        dpi=180
    )

    plt.close(fig)

    print("Saved angular diagnostics to", OUT)


if __name__ == "__main__":
    main()
