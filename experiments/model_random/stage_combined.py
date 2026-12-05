
"""Combine the pilot, full stage-noise study, and Juliette's doorway reference."""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.model_random.stage_analysis import (
    ROOT, BANKS, STAGES, LABELS,
    analyze, read_csv, write_csv, doorway_context
)

PILOT, FULL = 1000, 30000

STAT_FIELDS = {
    "paired_scenes",
    "layout_seeds",
    "pooled_effect",
    "equal_seed_effect",
    "lo95",
    "hi95"
}

COMPARE_FILES = (
    "persistence_comparison.csv",
    "stage_comparison.csv",
    "policy_comparison.csv"
)


def policy_hashes(root, total, policies):
    layouts, size, horizon = BANKS[total]
    raw = root / "position_study/model_random/stage_noise_v1"

    hashes = {}

    for p in policies:
        files = list(raw.glob(
            f"{p}_*_layout{layouts[0]}_n{size}_h{horizon}.csv"
        ))

        if len(files) != 1:
            raise ValueError(
                f"Expected exactly one raw batch for {p}, {total} cases"
            )

        with files[0].open(newline="") as stream:
            hashes[p] = next(
                csv.DictReader(stream)
            )["checkpoint_sha256"]

    return hashes


def join_contrasts(pilot, full):
    """Match conditions while keeping evaluation banks separate."""

    keys = [
        k for k in pilot[0]
        if k not in STAT_FIELDS
    ]

    def index(rows):
        result = {
            tuple(r[k] for k in keys): r
            for r in rows
        }

        if len(result) != len(rows):
            raise ValueError("Duplicate contrast keys")

        return result

    a, b = index(pilot), index(full)

    if a.keys() != b.keys():
        raise ValueError(
            "Pilot and full evaluation conditions differ"
        )

    rows = []

    for key in sorted(a):
        p, f = a[key], b[key]

        pe = p["equal_seed_effect"]
        fe = f["equal_seed_effect"]

        rows.append(dict(
            **dict(zip(keys, key)),
            pilot_n=p["paired_scenes"],
            full_n=f["paired_scenes"],
            pilot_layout_seeds=p["layout_seeds"],
            full_layout_seeds=f["layout_seeds"],
            pilot_effect=pe,
            full_pooled_effect=f["pooled_effect"],
            full_effect=fe,
            full_lo95=f["lo95"],
            full_hi95=f["hi95"],
            full_minus_pilot=(
                float(fe) - float(pe)
                if pe != "" and fe != ""
                else ""
            )
        ))

    return rows


def primary_rows(rows, block="75"):
    return [
        r for r in rows
        if r["angle_deg"] == "90"
        and r["block"] == block
        and r["subset"] == "common"
        and r["metric"] == "delay_actions"
    ]


def number(value):
    return float(value) if value != "" else np.nan


def make_figures(out, conditions, contrasts, doorway):
    policies = sorted({
        r["policy"] for r in conditions
    })

    x = np.arange(len(STAGES))

    # Figure 1: Persistence replication.
    fig, axes = plt.subplots(
        2,
        len(policies),
        squeeze=False,
        figsize=(5.5 * len(policies), 7.5),
        layout="constrained"
    )

    for j, block in enumerate(("15", "75")):
        lookup = {
            (r["policy"], r["stage"]): r
            for r in primary_rows(contrasts, block)
        }

        for p, ax in zip(policies, axes[j]):
            rows = [
                lookup[p, s] for s in STAGES
            ]

            pilot = [
                number(r["pilot_effect"]) for r in rows
            ]

            full = [
                number(r["full_effect"]) for r in rows
            ]

            ax.scatter(
                x - 0.12,
                pilot,
                label="Pilot (1,000)",
                color="#2878B5"
            )

            ax.scatter(
                x + 0.12,
                full,
                label="Full (30,000)",
                color="#D55E00"
            )

            valid = [
                i for i, r in enumerate(rows)
                if r["full_lo95"] != ""
            ]

            if valid:
                ys = np.asarray([
                    full[i] for i in valid
                ])

                lo = np.asarray([
                    float(rows[i]["full_lo95"])
                    for i in valid
                ])

                hi = np.asarray([
                    float(rows[i]["full_hi95"])
                    for i in valid
                ])

                ax.errorbar(
                    x[valid] + 0.12,
                    ys,
                    yerr=[ys - lo, hi - ys],
                    fmt="none",
                    capsize=4,
                    color="#D55E00"
                )

            ax.set(
                title=f"{p} | hold {block} vs 1",
                ylabel="Extra delay (actions)",
                xticks=x,
                xticklabels=LABELS
            )

            ax.axhline(
                0, color="gray", linewidth=0.8
            )

            ax.grid(axis="y", alpha=0.2)
            ax.legend(fontsize=8)

    fig.savefig(
        out / "persistence_replication.png",
        dpi=200
    )
    plt.close(fig)

    # Figure 2: Milestone eligibility.
    coverage = {
        (
            r["evaluation_cases"],
            r["policy"],
            r["stage"]
        ): float(r["exposure_pct"])
        for r in conditions
        if r["angle_deg"] == "45"
        and r["block"] == "1"
    }

    fig, axes = plt.subplots(
        1,
        len(policies),
        squeeze=False,
        figsize=(5.5 * len(policies), 4),
        layout="constrained"
    )

    for p, ax in zip(policies, axes[0]):
        for total, offset, label, color in [
            (PILOT, -0.18, "Pilot", "#2878B5"),
            (FULL, 0.18, "Full", "#D55E00")
        ]:
            ax.bar(
                x + offset,
                [
                    coverage[total, p, s]
                    for s in STAGES
                ],
                0.36,
                label=label,
                color=color
            )

        ax.set(
            title=p,
            ylabel="Eligible scenes (%)",
            ylim=(0, 105),
            xticks=x,
            xticklabels=LABELS
        )

        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.2)

    fig.savefig(
        out / "eligibility_replication.png",
        dpi=200
    )
    plt.close(fig)

    # Figure 3: Juliette's doorway reference.
    if doorway:
        fig, ax = plt.subplots(
            figsize=(7, 4),
            layout="constrained"
        )

        x = np.arange(len(doorway))

        ax.bar(
            x - 0.18,
            [r["straight_reward_pct"] for r in doorway],
            0.36,
            label="Straight-line reward",
            color="#2878B5"
        )

        ax.bar(
            x + 0.18,
            [r["path_reward_pct"] for r in doorway],
            0.36,
            label="Path reward",
            color="#009E73"
        )

        ax.set(
            xlabel="Door width",
            ylabel="Healthy delivery by action 300 (%)",
            ylim=(0, 105),
            xticks=x,
            xticklabels=[
                f"{r['door_width']:.2f}"
                for r in doorway
            ]
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.2)

        fig.savefig(
            out / "juliette_doorway_reference.png",
            dpi=200
        )
        plt.close(fig)


def combine(root=ROOT):
    reference = (
        root
        / "results/model_random/collaborators/juliette"
    )

    if not all(
        (reference / name).is_file()
        for name in (
            "doorway_healthy.csv",
            "doorway_path.csv"
        )
    ):
        raise FileNotFoundError(
            "Import both Juliette doorway CSVs "
            "before combining the reports"
        )

    # Rebuild both analyses from raw evaluation records.
    inputs = {
        n: analyze(root, n)
        for n in (PILOT, FULL)
    }

    conditions = [
        dict(evaluation_cases=n, **r)
        for n in (PILOT, FULL)
        for r in read_csv(
            inputs[n] / "stage_conditions.csv"
        )
    ]

    policies = sorted({
        r["policy"] for r in conditions
    })

    if (
        policy_hashes(root, PILOT, policies)
        != policy_hashes(root, FULL, policies)
    ):
        raise ValueError(
            "Pilot and full runs used different checkpoint weights"
        )

    out = (
        root
        / "results/model_random/stage_noise"
        / "combined_1000_30000"
    )

    out.mkdir(parents=True, exist_ok=True)

    write_csv(
        out / "combined_conditions.csv",
        conditions
    )

    joined = {}

    for filename in COMPARE_FILES:
        joined[filename] = join_contrasts(
            read_csv(inputs[PILOT] / filename),
            read_csv(inputs[FULL] / filename)
        )

        write_csv(
            out / filename.replace(
                "_comparison", "_replication"
            ),
            joined[filename]
        )

    doorway = doorway_context(root, out)

    if not doorway:
        raise FileNotFoundError(
            "Import both Juliette doorway CSVs "
            "into results/model_random/collaborators/juliette"
        )

    persistence = joined["persistence_comparison.csv"]

    make_figures(
        out, conditions, persistence, doorway
    )

    def fmt(v):
        return "NA" if v == "" else f"{float(v):.2f}"

    lines = [
        "# Combined stage-noise analysis",
        "",
        "Pilot: 1,000 cases (20 scenes per condition). "
        "Full: 30,000 cases (600 scenes per condition "
        "across five fresh layout seeds). "
        "Both use the same verified checkpoints.",
        "",
        "## Persistent ±90° misalignment versus independent jitter",
        "",
        "Positive effects indicate additional impairment. "
        "This table uses common eligible scenes.",
        "",
        "| Policy | Stage | Pilot n | Pilot delay | Full n | Full delay | Full 95% interval |",
        "|---|---|---:|---:|---:|---:|---|"
    ]

    order = {
        s: i for i, s in enumerate(STAGES)
    }

    for r in sorted(
        primary_rows(persistence),
        key=lambda r: (
            r["policy"], order[r["stage"]]
        )
    ):
        interval = (
            "NA"
            if r["full_lo95"] == ""
            else f"[{fmt(r['full_lo95'])}, {fmt(r['full_hi95'])}]"
        )

        lines.append(
            f"| {r['policy']} | {r['stage']} | "
            f"{r['pilot_n']} | {fmt(r['pilot_effect'])} | "
            f"{r['full_n']} | {fmt(r['full_effect'])} | "
            f"{interval} |"
        )

    lines += [
        "",
        "## Additional persistence contrast: ±90°, hold 15 versus hold 1",
        "",
        "Exploratory comparison motivated by the pilot.",
        "",
        "| Policy | Stage | Pilot n | Pilot delay | Full n | Full delay | Full 95% interval |",
        "|---|---|---:|---:|---:|---:|---|"
    ]

    for r in sorted(
        primary_rows(persistence, "15"),
        key=lambda r: (
            r["policy"], order[r["stage"]]
        )
    ):
        interval = (
            "NA"
            if r["full_lo95"] == ""
            else f"[{fmt(r['full_lo95'])}, {fmt(r['full_hi95'])}]"
        )

        lines.append(
            f"| {r['policy']} | {r['stage']} | "
            f"{r['pilot_n']} | {fmt(r['pilot_effect'])} | "
            f"{r['full_n']} | {fmt(r['full_effect'])} | "
            f"{interval} |"
        )

    lines += [
        "",
        "![Persistence replication](persistence_replication.png)",
        "",
        "![Milestone eligibility](eligibility_replication.png)",
        "",
        "## Juliette's doorway experiment: geometry and directional precision",
        "",
        "| Door width | Straight-line reward (%) | Path reward (%) | Gain (pp) |",
        "|---|---:|---:|---:|"
    ]

    for r in doorway:
        lines.append(
            f"| {r['door_width']:.2f} | "
            f"{r['straight_reward_pct']:.2f} | "
            f"{r['path_reward_pct']:.2f} | "
            f"{r['path_gain_pp']:.2f} |"
        )

    lines += [
        "",
        "![Healthy doorway reference](juliette_doorway_reference.png)",
        "",
        "Source: [Juliette's doorway branch]"
        "(https://github.com/juliettemichielsen/"
        "Reinforcement-Learning-Project/tree/juliette/doorway).",
        "",
        "Her healthy-team results motivate testing angular "
        "persistence around doorway crossing. "
        "The stage-noise trials are open-floor results, "
        "so this reference does not establish "
        "a joint doorway-noise effect.",
        "",
        "## Interpretation and reproducibility",
        "",
        "- Pilot and full results are shown separately; "
        "the pilot is not pooled into the full estimate.",
        "- Full intervals describe five nonempty layout-seed means "
        "for fixed checkpoints, not training-seed variation.",
        "- Common eligible scenes must reach all four physical "
        "milestones in time. This selects a subset of initial scenes.",
        "- Stage, persistence and policy comparisons are provided "
        "in the replication CSVs. The full-minus-pilot value "
        "is descriptive, not a paired statistical contrast "
        "between independent banks.",
        "- [Pilot report](../stage_1000_episodes/analysis/COMPARISON.md)",
        "- [Full report](../stage_30000_episodes/analysis/COMPARISON.md)"
    ]

    (out / "COMBINED_ANALYSIS.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print(f"Combined report: {out}")

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    combine()
