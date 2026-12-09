
"""Analysis of MAPPO training and standardized fault benchmarks."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt

ROOT = Path("results/model_random/training")
OUT = ROOT / "analysis"

ARMS = ("control", "jitter", "persistent")
SEEDS = range(201, 206)
COLOURS = ("#64748b", "#3686b7", "#059669")


# ============================================================
# 1. DATA UTILITIES
# ============================================================

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(filename, rows):
    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def name(arm, seed):
    return f"random_{arm}_s{seed}"


# ============================================================
# 2. ANGULAR-NOISE BENCHMARK
# ============================================================

def angular():
    rows = read(ROOT / "full/summary.csv")

    legacy = {
        (r["stage"], r["angle"], r["hold"], r["noise"]): r
        for r in read(ROOT / "legacy_baseline/summary.csv")
    }

    cells = defaultdict(dict)

    for r in rows:
        key = (
            r["stage"],
            r["angle"],
            r["hold"],
            r["noise"]
        )

        cells[key][r["who"]] = r

    assert len(cells) == len(legacy) == 50

    report = []

    for key, cell in sorted(cells.items()):

        assert len(cell) == 15

        for arm in ARMS:

            data = [
                cell[name(arm, s)]
                for s in SEEDS
            ]

            values = [
                float(r["success_pct"])
                for r in data
            ]

            report.append(dict(
                stage=key[0],
                angle=key[1],
                hold=key[2],
                noise=key[3],
                arm=arm,
                training_seeds=5,

                success_pct=mean(values),

                success_sd_pp=stdev(values),

                success_drop_pp=mean(
                    float(r["success_drop_pp"])
                    for r in data
                ),

                capped_delay=mean(
                    float(r["capped_delay"])
                    for r in data
                ),

                eligible_pct=100 * mean(
                    int(r["eligible"]) / int(r["episodes"])
                    for r in data
                ),

                legacy_baseline_pct=float(
                    legacy[key]["success_pct"]
                )
            ))

    save("angular_benchmark.csv", report)

    return report


# ============================================================
# 3. JULIETTE'S NATIVE DATABASE BENCHMARK
# ============================================================

def native():

    def groups(who):

        rows = read(
            ROOT / "native_test_50" / who / "episodes.csv"
        )

        assert len(rows) == 2400, (
            f"{who}: expected 2400 episodes"
        )

        out = defaultdict(dict)

        for r in rows:

            key = (r["faults"], r["noise"])
            scene = (r["id"], r["episode"])

            out[key][scene] = int(r["delivered"])

        assert len(out) == 24

        return out

    legacy = groups("baseline")

    all_runs = {
        name(a, s): groups(name(a, s))
        for a in ARMS
        for s in SEEDS
    }

    report = []

    for key, ref in sorted(legacy.items()):

        scene_ids = set(ref)

        for arm in ARMS:

            rates = []
            gains = []

            for seed in SEEDS:

                a = all_runs[name(arm, seed)][key]
                c = all_runs[name("control", seed)][key]

                assert set(a) == set(c) == scene_ids

                rates.append(
                    100 * mean(a.values())
                )

                gains.append(
                    100 * mean(
                        a[k] - c[k]
                        for k in scene_ids
                    )
                )

            report.append(dict(
                faults=key[0],
                noise=key[1],
                arm=arm,
                training_seeds=5,

                success_pct=mean(rates),

                success_sd_pp=stdev(rates),

                gain_vs_control_pp=mean(gains),

                gain_sd_pp=stdev(gains),

                legacy_baseline_pct=100 * mean(
                    ref.values()
                )
            ))

    save("native_benchmark.csv", report)


# ============================================================
# 4. MAPPO LEARNING CURVES
# ============================================================

def curves():

    fig, ax = plt.subplots(figsize=(9, 5))

    for arm, color in zip(ARMS, COLOURS):

        series = []

        for seed in SEEDS:

            rows = read(
                Path("runs") /
                name(arm, seed) /
                "log.csv"
            )

            assert len(rows) == 200

            x = [
                int(r["frames"])
                for r in rows
            ]

            y = [
                100 * float(r["success_rate"])
                for r in rows
            ]

            # Rolling mean over ten training rounds.
            series.append([
                mean(y[max(0, i-9):i+1])
                for i in range(len(y))
            ])

        mid = [
            mean(v)
            for v in zip(*series)
        ]

        sd = [
            stdev(v)
            for v in zip(*series)
        ]

        ax.plot(
            x,
            mid,
            label=arm,
            color=color
        )

        ax.fill_between(
            x,
            [max(0, m-d) for m, d in zip(mid, sd)],
            [min(100, m+d) for m, d in zip(mid, sd)],
            alpha=0.15,
            color=color
        )

    ax.set(
        xlabel="Environment frames",
        ylabel="Training success (%)",
        title="MAPPO learning curves (10-round mean; shading = seed SD)"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "learning_curves.png",
        dpi=180
    )

    plt.close(fig)


# ============================================================
# 5. UNSEEN TEMPORAL PERSISTENCE
# ============================================================

def plot_angular(report):

    stages = (
        "approach",
        "contact",
        "transport50",
        "goal80"
    )

    noises = sorted({
        r["noise"]
        for r in report
    })

    fig, axes = plt.subplots(
        1,
        len(noises),
        figsize=(11, 4.5),
        sharey=True
    )

    for ax, noise in zip(axes, noises):

        for arm, color in zip(ARMS, COLOURS):

            data = {
                r["stage"]: r
                for r in report
                if r["arm"] == arm
                and r["angle"] == "90"
                and r["hold"] == "75"
                and r["noise"] == noise
            }

            ax.plot(
                stages,
                [
                    data[s]["success_pct"]
                    for s in stages
                ],
                "o-",
                color=color,
                label=arm
            )

        ax.set_title(noise)
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel(
        "Delivery success by 300 (%)"
    )

    axes[0].legend()

    fig.suptitle(
        "Unseen persistent ±90° angular disturbance"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "unseen_persistence.png",
        dpi=180
    )

    plt.close(fig)


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Analysing angular-noise benchmark...")
    report = angular()

    print("Analysing native database benchmark...")
    native()

    print("Generating MAPPO learning curves...")
    curves()

    print("Generating unseen persistence figure...")
    plot_angular(report)

    print("\nAnalysis completed.")
    print("Saved tables and figures to", OUT)
