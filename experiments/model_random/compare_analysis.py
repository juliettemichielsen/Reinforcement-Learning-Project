
"""Analyze matched model-random rollouts without running new simulations."""

import argparse
import csv
from pathlib import Path
from statistics import stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

STAGES = ("early", "middle", "late", "random")
ANGLES = (15, 45, 90)
HEALTHY = ("healthy", "none", 0)

CASES = [HEALTHY] + [
    (mode, stage, angle)
    for stage in STAGES
    for mode, angle in [("direction", a) for a in ANGLES]
    + [("replacement", 0)]
]

BANKS = {
    544: ([951501], 16, 300),
    102000: ([951519, 951537, 951553, 951571, 951589], 200, 900),
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def condition(row):
    return row["mode"], row["stage"], int(row["angle_deg"])


def load_bank(root, total):
    """Select the exact completed evaluation bank and match scenes."""

    layouts, size, horizon = BANKS[total]

    folder = root / "results/model_random" / f"noise_{total}_episodes"
    raw = root / "position_study/model_random"

    summary = read_csv(folder / "summary.csv")

    expected = {
        (r["policy"], int(r["mass"]), *condition(r)): r
        for r in summary
    }

    policies = sorted({k[0] for k in expected})
    masses = sorted({k[1] for k in expected})

    keys = {
        (p, m, *c)
        for p in policies
        for m in masses
        for c in CASES
    }

    if (
        len(expected) != len(summary)
        or set(expected) != keys
        or len(keys) * len(layouts) * size != total
        or any(
            int(r["episodes"]) != len(layouts) * size
            for r in summary
        )
    ):
        raise ValueError("Summary is incomplete or has the wrong evaluation design")

    data = {}
    signatures = {}
    schedules = {}
    checkpoints = {}

    for p in policies:
        for m in masses:
            batches = {c: [] for c in CASES}

            for layout in layouts:
                matches = list(raw.glob(
                    f"{p}_*_layout{layout}_m{m}_n{size}_h{horizon}.csv"
                ))

                if len(matches) != 1:
                    raise ValueError(
                        f"Expected one raw batch for {p}, "
                        f"mass {m}, layout {layout}; found {len(matches)}"
                    )

                rows = read_csv(matches[0])
                grouped = {c: {} for c in CASES}

                for r in rows:
                    c = condition(r)
                    i = int(r["scene"])

                    t, h, o = (
                        int(r[k])
                        for k in ("delivery_step", "healthy_step", "onset")
                    )

                    victim = int(r["victim"])
                    duration = int(r["duration"])

                    expected_onset = {
                        "none": -1,
                        "early": 0,
                        "middle": 75,
                        "late": 150
                    }

                    if (
                        r["policy"] != p
                        or int(r["mass"]) != m
                        or int(r["layout"]) != layout
                        or int(r["horizon"]) != horizon
                        or c not in grouped
                        or not 0 <= i < size
                        or i in grouped[c]
                        or not 1 <= t <= horizon + 1
                        or not 1 <= h <= horizon + 1
                        or not 0 <= victim < 4
                        or duration != (0 if c == HEALTHY else 75)
                        or (c[1] == "random" and not 0 <= o <= 150)
                        or (
                            c[1] != "random"
                            and o != expected_onset[c[1]]
                        )
                    ):
                        raise ValueError(f"Invalid or duplicate record in {matches[0]}")

                    if checkpoints.setdefault(
                        p, r["checkpoint_sha256"]
                    ) != r["checkpoint_sha256"]:
                        raise ValueError(f"Mixed policy checkpoints for {p}")

                    if signatures.setdefault(
                        layout, r["start_hash"]
                    ) != r["start_hash"]:
                        raise ValueError("Initial-state hashes differ")

                    schedule = (victim, o, duration)

                    if schedules.setdefault(
                        (layout, i, c[1]), schedule
                    ) != schedule:
                        raise ValueError("Unmatched fault schedules")

                    if c != HEALTHY and min(t, h) <= o and t != h:
                        raise ValueError("Delivery changed before the fault began")

                    grouped[c][i] = (t, h, o)

                for c, scenes in grouped.items():
                    if set(scenes) != set(range(size)):
                        raise ValueError(
                            f"Incomplete condition {c} in {matches[0]}"
                        )

                    a = np.array([scenes[i] for i in range(size)])

                    h = np.array([
                        grouped[HEALTHY][i][0] for i in range(size)
                    ])

                    if not np.array_equal(a[:, 1], h):
                        raise ValueError(
                            "Healthy control does not match paired scenes"
                        )

                    batches[c].append(a)

            for c in CASES:
                data[p, m, *c] = np.stack(batches[c])

    return folder, horizon, policies, masses, expected, data


def paired_stats(values, label):
    """Conditional layout-bank interval for the five-seed full design."""

    per_layout = values.mean(axis=1)
    estimate = float(per_layout.mean())

    lo = hi = ""

    if len(per_layout) == 5:
        half = (
            2.7764451051977987
            * stdev(per_layout.tolist())
            / np.sqrt(5)
        )
        lo, hi = estimate - half, estimate + half

    return {
        label: estimate,
        label + "_lo95": lo,
        label + "_hi95": hi
    }


def metrics(a, horizon):
    t, h, o = a.transpose(2, 0, 1)

    delay = np.minimum(t, horizon) - np.minimum(h, horizon)
    risk = h > o

    return dict(
        episodes=t.size,
        at_risk=int(risk.sum()),
        success_300_pct=100 * (t <= 300).mean(),
        success_horizon_pct=100 * (t <= horizon).mean(),
        fault_delay=delay.mean(),
        at_risk_fault_delay=delay[risk].mean() if risk.any() else "",
        **paired_stats(
            100 * ((h <= 300).astype(float) - (t <= 300)),
            "success_drop_pp"
        ),
        **paired_stats(delay, "paired_delay"),
    )


def analyze(root, total):
    folder, horizon, policies, masses, expected, data = load_bank(
        root, total
    )

    condition_rows = []
    lookup = {}
    noise_rows = []
    policy_rows = []

    for key, a in data.items():
        p, m, mode, stage, angle = key
        values = metrics(a, horizon)

        for field in (
            "episodes",
            "at_risk",
            "success_300_pct",
            "success_horizon_pct",
            "fault_delay",
            "at_risk_fault_delay"
        ):
            x, y = values[field], expected[key][field]

            if not (
                x == y == ""
                or (
                    x != "" and y != ""
                    and np.isclose(float(x), float(y))
                )
            ):
                raise ValueError(
                    f"Raw and summary disagree for {key}: {field}"
                )

        row = dict(
            policy=p,
            mass=m,
            mode=mode,
            stage=stage,
            angle_deg=angle,
            **values
        )

        lookup[key] = row
        condition_rows.append(row)

    reference = "baseline" if "baseline" in policies else policies[0]

    # Compare directional noise and random-force replacement.
    for p in policies:
        for m in masses:
            for stage in STAGES:
                replacement = data[
                    p, m, "replacement", stage, 0
                ][:, :, 0]

                for angle in ANGLES:
                    direction = data[
                        p, m, "direction", stage, angle
                    ][:, :, 0]

                    noise_rows.append(dict(
                        policy=p,
                        mass=m,
                        stage=stage,
                        angle_deg=angle,
                        **paired_stats(
                            100 * (
                                (direction <= 300).astype(float)
                                - (replacement <= 300)
                            ),
                            "direction_success_gain_pp"
                        ),
                        **paired_stats(
                            np.minimum(replacement, horizon)
                            - np.minimum(direction, horizon),
                            "replacement_minus_direction_delay"
                        )
                    ))

            # Compare each policy with the baseline.
            if p == reference:
                continue

            for c in CASES[1:]:
                t, h, _ = data[p, m, *c].transpose(2, 0, 1)
                rt, rh, _ = data[reference, m, *c].transpose(2, 0, 1)

                penalty = (h <= 300).astype(float) - (t <= 300)
                ref_penalty = (rh <= 300).astype(float) - (rt <= 300)

                delay = np.minimum(t, horizon) - np.minimum(h, horizon)
                ref_delay = (
                    np.minimum(rt, horizon) - np.minimum(rh, horizon)
                )

                policy_rows.append(dict(
                    reference=reference,
                    policy=p,
                    mass=m,
                    mode=c[0],
                    stage=c[1],
                    angle_deg=c[2],
                    **paired_stats(
                        100 * (
                            (t <= 300).astype(float) - (rt <= 300)
                        ),
                        "policy_success_gain_pp"
                    ),
                    **paired_stats(
                        100 * (ref_penalty - penalty),
                        "penalty_saved_pp"
                    ),
                    **paired_stats(
                        ref_delay - delay,
                        "fault_delay_saved"
                    )
                ))

    out = folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    write_csv(out / "condition_comparison.csv", condition_rows)
    write_csv(out / "noise_comparison.csv", noise_rows)

    if policy_rows:
        write_csv(out / "policy_comparison.csv", policy_rows)

    # Figure 1: Angular noise sensitivity.
    fig, axes = plt.subplots(
        len(policies),
        len(masses),
        squeeze=False,
        figsize=(4.6 * len(masses), 3.6 * len(policies)),
        layout="constrained"
    )

    for i, p in enumerate(policies):
        for j, m in enumerate(masses):
            ax = axes[i, j]
            healthy = lookup[p, m, *HEALTHY]["success_300_pct"]

            for stage in STAGES:
                rates = [
                    lookup[p, m, "direction", stage, a]["success_300_pct"]
                    for a in ANGLES
                ]

                ax.plot(
                    (0, *ANGLES),
                    [healthy, *rates],
                    "o-",
                    label=stage.title()
                )

            ax.set(
                title=f"{p} | mass {m}",
                xlabel="Angular noise bound (degrees)",
                ylabel="Delivery by 300 (%)",
                xticks=(0, *ANGLES),
                ylim=(0, 105)
            )

            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)

    fig.savefig(out / "direction_sensitivity.png", dpi=200)
    plt.close(fig)

    # Figure 2: Fault timing and delivery delay.
    fig, axes = plt.subplots(
        len(policies),
        len(masses),
        squeeze=False,
        figsize=(4.6 * len(masses), 3.6 * len(policies)),
        layout="constrained"
    )

    x = np.arange(len(STAGES))

    for i, p in enumerate(policies):
        for j, m in enumerate(masses):
            ax = axes[i, j]

            for offset, mode, angle, label in [
                (-0.18, "direction", 90, "Direction ±90°"),
                (0.18, "replacement", 0, "Random replacement")
            ]:
                ys = [
                    lookup[p, m, mode, s, angle]["fault_delay"]
                    for s in STAGES
                ]

                ax.bar(x + offset, ys, 0.36, label=label)

            ax.set(
                title=f"{p} | mass {m}",
                ylabel=f"Delivery delay (actions, cap {horizon})",
                xticks=x,
                xticklabels=[s.title() for s in STAGES]
            )

            ax.axhline(0, color="gray", linewidth=0.8)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8)

    fig.savefig(out / "fault_timing.png", dpi=200)
    plt.close(fig)

    # Generate the Markdown research report.
    lines = [
        f"# Model-random comparison ({total:,} rollouts)",
        "",
        f"Matched evaluation: {len(BANKS[total][0])} layout seed(s), "
        f"{BANKS[total][1]} scenes per seed, "
        f"delivery deadline 300, time cap {horizon}.",
        "",
        "## Early ±90° directional noise versus random replacement",
        "",
        "| Policy | Mass | Healthy (%) | Direction (%) | Replacement (%) | Direction delay | Replacement delay |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for p in policies:
        for m in masses:
            h = lookup[p, m, *HEALTHY]
            a = lookup[p, m, "direction", "early", 90]
            b = lookup[p, m, "replacement", "early", 0]

            lines.append(
                f"| {p} | {m} | {h['success_300_pct']:.2f} | "
                f"{a['success_300_pct']:.2f} | "
                f"{b['success_300_pct']:.2f} | "
                f"{a['fault_delay']:.2f} | "
                f"{b['fault_delay']:.2f} |"
            )

    lines += [
        "",
        "![Directional sensitivity](direction_sensitivity.png)",
        "",
        "![Fault timing and delivery delay](fault_timing.png)",
        "",
        "## Interpretation",
        "",
        "- Positive success_drop_pp means delivery probability decreased relative to the policy's healthy control.",
        "- Positive penalty_saved_pp means the comparison policy lost fewer delivery points than the reference.",
        "- Positive replacement_minus_direction_delay means random replacement caused more capped delay.",
        "- Negative fault delay means faster capped delivery on this matched bank.",
        "- At-risk delay includes only scenes not yet delivered in the healthy control when the fault starts.",
        "- Intervals use the five layout-seed contrasts when available; the pilot provides no interval.",
        "- These are conditional estimates for fixed checkpoints. They do not measure training-seed uncertainty or establish teacher-to-student transfer.",
        "- Random replacement provides a mechanism-level bridge to Lei's study; the experiments have different checkpoints and layout banks.",
    ]

    (out / "COMPARISON.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print(f"Verified {total:,} matched rollouts. Analysis: {out}")

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--episodes",
        type=int,
        choices=tuple(BANKS),
        nargs="+",
        default=[544]
    )

    args = parser.parse_args()

    for total in args.episodes:
        analyze(ROOT, total)
