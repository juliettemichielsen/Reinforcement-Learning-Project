
"""Paired analysis of milestone-triggered faults and angular persistence."""

import argparse
import csv
from collections import defaultdict
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.model_random.stage_noise import (
    ROOT, STAGES, ANGLES, BLOCKS, CASES,
    FOLLOWUP, summarize, validate_batch
)

BANKS = {
    1000: ([971501], 20, 900),
    30000: (
        [971519, 971537, 971553, 971571, 971589],
        120, 900
    ),
}

LABELS = ("Approach", "Contact", "50% progress", "80% progress")

METRICS = (
    "success_drop_pp",
    "delay_actions",
    "progress_loss_75_pp",
    "progress_loss_150_pp"
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def case(row):
    return row["stage"], int(row["angle_deg"]), int(row["block"])


def load_bank(root, total, design):
    layouts, size, horizon = design

    folder = (
        root / "results/model_random/stage_noise"
        / f"stage_{total}_episodes"
    )

    raw = root / "position_study/model_random/stage_noise_v1"

    summary = read_csv(folder / "summary.csv")

    expected = {
        (r["policy"], *case(r)): r
        for r in summary
    }

    policies = sorted({k[0] for k in expected})

    keys = {
        (p, *c)
        for p in policies
        for c in CASES
    }

    if (
        len(summary) != len(expected)
        or set(expected) != keys
        or len(keys) * len(layouts) * size != total
        or any(
            int(r["episodes"]) != len(layouts) * size
            for r in summary
        )
    ):
        raise ValueError(
            "Incomplete summary or incorrect evaluation design"
        )

    data = {key: {} for key in keys}
    signatures, victims, checkpoints = {}, {}, {}

    batch_keys = {
        (*c, i)
        for c in CASES
        for i in range(size)
    }

    for p in policies:
        for layout in layouts:
            files = list(raw.glob(
                f"{p}_*_layout{layout}_n{size}_h{horizon}.csv"
            ))

            if len(files) != 1:
                raise ValueError(
                    f"Expected exactly one batch for {p}, "
                    f"layout {layout}; found {len(files)}"
                )

            rows = read_csv(files[0])

            found = {
                (*case(r), int(r["scene"]))
                for r in rows
            }

            if found != batch_keys or len(rows) != len(batch_keys):
                raise ValueError(
                    f"Incomplete or duplicated batch: {files[0]}"
                )

            validate_batch(rows, horizon)

            for r in rows:
                if (
                    r["policy"] != p
                    or int(r["layout"]) != layout
                    or int(r["horizon"]) != horizon
                    or int(r["mass"]) != 10
                ):
                    raise ValueError(
                        f"Wrong batch parameters: {files[0]}"
                    )

                if checkpoints.setdefault(
                    p, r["checkpoint_sha256"]
                ) != r["checkpoint_sha256"]:
                    raise ValueError("Mixed checkpoint versions")

                if signatures.setdefault(
                    layout, r["start_hash"]
                ) != r["start_hash"]:
                    raise ValueError("Initial layouts do not match")

                scene = (layout, int(r["scene"]))
                victim = int(r["victim"])

                if (
                    not 0 <= victim < 4
                    or victims.setdefault(scene, victim) != victim
                ):
                    raise ValueError("Victim identities do not match")

                data[p, *case(r)][scene] = r

    conditions = {}

    for key in sorted(data):
        rows = list(data[key].values())
        metrics = summarize(rows, horizon)

        for field, x in metrics.items():
            y = expected[key][field]

            if not (
                x == y == ""
                or (
                    x != "" and y != ""
                    and np.isclose(
                        float(x), float(y),
                        rtol=1e-9, atol=1e-9
                    )
                )
            ):
                raise ValueError(
                    f"Summary disagrees with raw data: {key}, {field}"
                )

        p, s, a, b = key

        onsets = [
            int(r["onset"])
            for r in rows
            if int(r["eligible"])
        ]

        conditions[key] = dict(
            policy=p,
            stage=s,
            angle_deg=a,
            block=b,
            median_onset=median(onsets) if onsets else "",
            **metrics
        )

    return folder, policies, data, conditions


def harm(row):
    """Positive values indicate impairment relative to healthy."""

    t, h, onset = (
        int(row[k])
        for k in ("delivery_step", "healthy_step", "onset")
    )

    deadline = onset + FOLLOWUP

    return np.array([
        100 * (int(h <= deadline) - int(t <= deadline)),
        min(t, deadline) - min(h, deadline),
        100 * float(row["progress_loss_75"]),
        100 * float(row["progress_loss_150"])
    ])


def paired_contrast(candidate, reference, common):
    """Compare matched, eligible scenes."""

    if candidate.keys() != reference.keys():
        raise ValueError("Unmatched scene banks")

    groups = defaultdict(list)

    for scene in sorted(candidate):
        a, b = candidate[scene], reference[scene]

        if not int(a["eligible"]) or not int(b["eligible"]):
            continue

        if common and not (
            int(a["common_eligible"])
            and int(b["common_eligible"])
        ):
            continue

        groups[scene[0]].append(harm(a) - harm(b))

    n = sum(len(v) for v in groups.values())
    seed_count = len(groups)

    for i, metric in enumerate(METRICS):
        pooled = seed_mean = lo = hi = ""

        if n:
            pooled = float(
                np.concatenate(
                    list(groups.values()), axis=0
                )[:, i].mean()
            )

            seed_means = [
                float(np.asarray(v)[:, i].mean())
                for v in groups.values()
            ]

            seed_mean = mean(seed_means)

            if seed_count == 5:
                half = (
                    2.7764451051977987
                    * stdev(seed_means)
                    / np.sqrt(5)
                )

                lo = seed_mean - half
                hi = seed_mean + half

        yield dict(
            metric=metric,
            paired_scenes=n,
            layout_seeds=seed_count,
            pooled_effect=pooled,
            equal_seed_effect=seed_mean,
            lo95=lo,
            hi95=hi
        )


def make_comparisons(policies, data):
    persistence, stages, policy = [], [], []
    reference_policy = "baseline" if "baseline" in policies else policies[0]

    for p in policies:
        for s in STAGES:
            for a in ANGLES:

                # Persistent error versus independent jitter.
                for b in (15, 75):
                    for common in (False, True):
                        for stats in paired_contrast(
                            data[p, s, a, b],
                            data[p, s, a, 1],
                            common
                        ):
                            persistence.append(dict(
                                policy=p,
                                stage=s,
                                angle_deg=a,
                                block=b,
                                reference_block=1,
                                subset="common" if common else "eligible",
                                **stats
                            ))

                # Physical stage versus initial approach.
                if s != "approach":
                    for b in BLOCKS:
                        for stats in paired_contrast(
                            data[p, s, a, b],
                            data[p, "approach", a, b],
                            True
                        ):
                            stages.append(dict(
                                policy=p,
                                stage=s,
                                reference_stage="approach",
                                angle_deg=a,
                                block=b,
                                subset="common",
                                **stats
                            ))

                # Other checkpoints versus the baseline.
                if p != reference_policy:
                    for b in BLOCKS:
                        for common in (False, True):
                            for stats in paired_contrast(
                                data[p, s, a, b],
                                data[reference_policy, s, a, b],
                                common
                            ):
                                policy.append(dict(
                                    policy=p,
                                    reference_policy=reference_policy,
                                    stage=s,
                                    angle_deg=a,
                                    block=b,
                                    subset=(
                                        "common_intersection"
                                        if common
                                        else "eligible_intersection"
                                    ),
                                    **stats
                                ))

    return persistence, stages, policy


def make_figures(out, policies, conditions):
    x = np.arange(len(STAGES))
    colors = ("#2878B5", "#E69F00", "#009E73")

    # Figure 1: Milestone eligibility.
    fig, ax = plt.subplots(
        figsize=(8, 4), layout="constrained"
    )

    width = 0.8 / len(policies)

    for i, p in enumerate(policies):
        rows = [
            conditions[p, s, 45, 1]
            for s in STAGES
        ]

        offset = (i - (len(policies) - 1) / 2) * width

        ax.bar(
            x + offset,
            [r["exposure_pct"] for r in rows],
            width,
            label=p
        )

    ax.set(
        ylabel="Eligible scenes (%)",
        ylim=(0, 105),
        xticks=x,
        xticklabels=LABELS
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.savefig(out / "stage_eligibility.png", dpi=200)
    plt.close(fig)

    def number(v):
        return float(v) if v != "" else np.nan

    # Figures 2 and 3: Persistence sensitivity.
    for field, ylabel, name in [
        (
            "common_delay",
            "Matched capped delay (actions)",
            "persistence_sensitivity.png"
        ),
        (
            "common_success_drop_pp",
            "Delivery loss (percentage points)",
            "stage_success_loss.png"
        )
    ]:
        fig, axes = plt.subplots(
            len(policies),
            len(ANGLES),
            squeeze=False,
            figsize=(11, 3.6 * len(policies)),
            layout="constrained"
        )

        for i, p in enumerate(policies):
            for j, a in enumerate(ANGLES):
                ax = axes[i, j]

                for b, color in zip(BLOCKS, colors):
                    values = [
                        number(conditions[p, s, a, b][field])
                        for s in STAGES
                    ]

                    ax.plot(
                        x, values, "o-",
                        color=color,
                        label=f"Hold {b} actions"
                    )

                n = conditions[
                    p, "approach", a, 1
                ]["common_eligible"]

                ax.set(
                    title=f"{p} | ±{a}° | common n={n}",
                    ylabel=ylabel,
                    xticks=x,
                    xticklabels=LABELS
                )

                ax.axhline(0, color="gray", linewidth=0.8)
                ax.grid(alpha=0.2)
                ax.legend(fontsize=8)

                if n == 0:
                    ax.text(
                        0.5, 0.5,
                        "No common eligible scenes",
                        transform=ax.transAxes,
                        ha="center"
                    )

        fig.savefig(out / name, dpi=200)
        plt.close(fig)

    # Figure 4: Progress during and after the fault.
    fig, axes = plt.subplots(
        len(policies), 2,
        squeeze=False,
        figsize=(11, 3.6 * len(policies)),
        layout="constrained"
    )

    for i, p in enumerate(policies):
        for j, b in enumerate((1, 75)):
            ax = axes[i, j]

            for field, offset, label, color in [
                (
                    "common_progress_loss_75",
                    -0.18,
                    "Burst end (+75)",
                    colors[0]
                ),
                (
                    "common_progress_loss_150",
                    0.18,
                    "After recovery (+150)",
                    colors[1]
                )
            ]:
                values = [
                    100 * number(conditions[p, s, 90, b][field])
                    for s in STAGES
                ]

                ax.bar(
                    x + offset, values, 0.36,
                    label=label, color=color
                )

            ax.set(
                title=f"{p} | ±90° | hold {b}",
                ylabel="Progress loss (percentage points)",
                xticks=x,
                xticklabels=LABELS
            )

            ax.axhline(0, color="gray", linewidth=0.8)
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.2)

    fig.savefig(out / "progress_recovery.png", dpi=200)
    plt.close(fig)


def doorway_context(root, out):
    """Optional reference table from Juliette's imported results."""

    folder = root / "results/model_random/collaborators/juliette"

    paths = [
        folder / "doorway_healthy.csv",
        folder / "doorway_path.csv"
    ]

    if not all(p.is_file() for p in paths):
        return []

    groups = []

    for path, controller in zip(
        paths, ("door_healthy", "door_path")
    ):
        rows = [
            r for r in read_csv(path)
            if r["controller"] == controller
        ]

        data = {
            (float(r["door_width"]), int(r["mirror"])):
                float(r["delivered"])
            for r in rows
        }

        if (
            len(data) != len(rows)
            or not data
            or any(int(r["n_faulty"]) != 0 for r in rows)
        ):
            raise ValueError(
                f"Unexpected doorway reference data: {path}"
            )

        groups.append(data)

    if groups[0].keys() != groups[1].keys():
        raise ValueError("Different doorway reference layout banks")

    rows = []

    for width in sorted(
        {w for w, _ in groups[0]}, reverse=True
    ):
        keys = [
            k for k in groups[0]
            if k[0] == width
        ]

        straight, path = [
            100 * mean(g[k] for k in keys)
            for g in groups
        ]

        rows.append(dict(
            door_width=width,
            mirrored_layouts=len(keys),
            straight_reward_pct=straight,
            path_reward_pct=path,
            path_gain_pp=path - straight
        ))

    write_csv(out / "doorway_context.csv", rows)

    return rows


def analyze(root, total, design=None):
    design = BANKS[total] if design is None else design

    folder, policies, data, conditions = load_bank(
        root, total, design
    )

    persistence, stages, policy = make_comparisons(
        policies, data
    )

    out = folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    write_csv(
        out / "stage_conditions.csv",
        list(conditions.values())
    )

    write_csv(
        out / "persistence_comparison.csv", persistence
    )

    write_csv(
        out / "stage_comparison.csv", stages
    )

    if policy:
        write_csv(out / "policy_comparison.csv", policy)

    make_figures(out, policies, conditions)

    doorway = doorway_context(root, out)

    def fmt(v):
        return "NA" if v == "" else f"{v:.2f}"

    lines = [
        f"# Stage-dependent angular noise ({total:,} evaluation cases)",
        "",
        f"Matched bank: {len(design[0])} layout seeds, "
        f"{design[1]} scenes per seed, horizon {design[2]}, "
        f"post-onset delivery window {FOLLOWUP}.",
        "",
        "## Primary persistence contrast: ±90°, hold 75 versus hold 1",
        "",
        "| Policy | Stage | Common n | Extra delay (actions, pooled) | Equal-seed effect | 95% interval |",
        "|---|---|---:|---:|---:|---|",
    ]

    for r in persistence:
        if (
            r["angle_deg"],
            r["block"],
            r["subset"],
            r["metric"]
        ) != (90, 75, "common", "delay_actions"):
            continue

        interval = (
            "NA" if r["lo95"] == ""
            else f"[{fmt(r['lo95'])}, {fmt(r['hi95'])}]"
        )

        lines.append(
            f"| {r['policy']} | {r['stage']} | "
            f"{r['paired_scenes']} | "
            f"{fmt(r['pooled_effect'])} | "
            f"{fmt(r['equal_seed_effect'])} | {interval} |"
        )

    lines += [
        "",
        "![Eligibility](stage_eligibility.png)",
        "",
        "![Persistence and delay](persistence_sensitivity.png)",
        "",
        "![Delivery loss](stage_success_loss.png)",
        "",
        "![Progress recovery](progress_recovery.png)",
        "",
        "## Interpretation",
        "",
        "- Every contrast is candidate minus reference; positive means more impairment.",
        "- Eligibility requires a healthy milestone early enough for 300 post-onset actions.",
        "- Common subsets contain scenes eligible for all four stages within a policy. "
        "Policy contrasts intersect eligible scenes across both policies; their trigger times may differ.",
        "- Common subsets describe eligible scenes rather than the entire layout population.",
        "- Progress loss is the healthy minus faulted normalized progress, expressed in percentage points.",
        "- Pooled effects weight scenes equally; intervals use five nonempty layout means with equal seed weight.",
        "- Pilot and empty or incomplete seed subsets have no interval. Intervals are descriptive for fixed checkpoints, "
        "not evidence across independent training runs; multiple contrasts are exploratory.",
        "- Fault exposure can end early if delivery succeeds. No fault is injected into ineligible scenes.",
        "",
        "## Juliette's doorway motivation",
        "",
        "Doorway geometry imposes a bottleneck where directional precision and coordination may matter more. "
        "The existing healthy results motivate a future matched test of angular persistence before, during "
        "and after passing through the opening. They are separate reference observations, not stage-noise outcomes.",
    ]

    if doorway:
        lines += [
            "",
            "| Door width | Straight reward (%) | Path reward (%) | Gain (pp) |",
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
        "Source: [Juliette's doorway branch]"
        "(https://github.com/juliettemichielsen/"
        "Reinforcement-Learning-Project/tree/juliette/doorway)."
    ]

    (out / "COMPARISON.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print(
        f"Verified {total:,} evaluation cases. Analysis: {out}"
    )

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        choices=tuple(BANKS),
        default=[1000]
    )

    args = parser.parse_args()

    for total in args.episodes:
        analyze(ROOT, total)
