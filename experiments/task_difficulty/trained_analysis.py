
"""Analyse database test results or replay the original task-difficulty protocol."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev


ROOT = Path("results/task_difficulty/database_mass")
MANIFEST = Path("results/database/manifest.csv")

MASSES = (10, 15, 20, 25, 30)
SEEDS = (201, 202, 203, 204, 205)
LAYOUTS = (931501, 931519, 931537, 931553, 931571)

VERIFIED = ("healthy", "single_75", "single_150", "double_75")
ACTUATOR = ("gain_0.75", "gain_0.5", "gain_0.25")

METRICS = (
    "success_300_pct",
    "success_horizon_pct",
    "capped_time",
    "fault_delay",
    "fault_cost_300_pp"
)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".tmp")

    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    tmp.replace(path)


def audit():

    train_ids = {
        r["id"] for r in read(MANIFEST)
        if r["split"] == "train"
        and r["env"] == "open"
        and r["robots"] == "4"
    }

    manifest_hash = sha(MANIFEST)
    baseline_hash = sha(Path("runs/baseline/policy.pt"))

    for seed in SEEDS:

        pair = []
        configs = []

        for arm, expected in (
            ("fixed", {10: 200}),
            ("mass", {m: 40 for m in MASSES})
        ):

            run = Path(f"runs/db_{arm}_s{seed}")

            cfg = json.loads(
                (run / "config.json").read_text()
            )
            done = json.loads(
                (run / "completed.json").read_text()
            )

            missions = read(run / "missions.csv")
            log = read(run / "log.csv")

            assert done == {
                "rounds": 200,
                "frames": 1980000
            }, run

            assert cfg["seed"] == seed
            assert cfg["n_iters"] == 200
            assert cfg["frames_per_batch"] == 9900
            assert cfg["n_agents"] == 4
            assert cfg["scenario"] == "open"
            assert set(cfg["training_masses"]) == set(expected)
            assert (run / "policy.pt").is_file()

            assert cfg["dataset_manifest_sha256"] == manifest_hash
            assert cfg["init_actor_sha256"] == baseline_hash

            assert len(missions) == len(log) == 200

            assert len({
                r["round_seed"] for r in missions
            }) == 200

            assert [int(r["frames"]) for r in log] == [
                9900 * (i + 1) for i in range(200)
            ]

            assert Counter(
                float(r["mass"]) for r in missions
            ) == expected

            assert all(
                r["id"] in train_ids
                and int(r["iter"]) == i
                for i, r in enumerate(missions)
            )

            pair.append([
                (r["id"], r["round_seed"])
                for r in missions
            ])

            configs.append({
                k: v for k, v in cfg.items()
                if k not in (
                    "run_name",
                    "package_mass",
                    "training_masses"
                )
            })

            print(
                f"{run.name}: partial missions sampled = "
                f"{sum('partial|' in r['faults'] for r in missions)}"
            )

        assert pair[0] == pair[1], seed
        assert configs[0] == configs[1], seed


def database_rows(who, mass, digest, manifest, starts):

    path = ROOT / "test" / who / f"m{mass}" / "episodes.csv"

    rows = read(path)

    expected = {
        (r["id"], i)
        for r in manifest
        for i in range(50)
    }

    assert len(rows) == 2400, path

    assert {
        (r["id"], int(r["episode"]))
        for r in rows
    } == expected, path

    lookup = {r["id"]: r for r in manifest}
    mh = sha(MANIFEST)

    for r in rows:

        assert r["who"] == who
        assert float(r["mass"]) == mass
        assert int(r["horizon"]) == 900

        assert r["checkpoint_sha256"] == digest
        assert r["manifest_sha256"] == mh

        assert all(
            r[k] == lookup[r["id"]][k]
            for k in (
                "env", "geometry", "robots",
                "seed", "noise", "faults", "split"
            )
        )

        physical = (
            r["env"],
            r["geometry"],
            r["robots"],
            r["seed"]
        )

        assert starts.setdefault(
            physical, r["start_hash"]
        ) == r["start_hash"], path

        t = (
            int(r["steps_to_delivery"])
            if r["steps_to_delivery"]
            else 901
        )

        assert 1 <= t <= 901

        yield (
            physical,
            r["noise"],
            int(r["episode"]),
            r["faults"],
            float(r["initial_distance"]),
            t
        )


def replay_rows(who, mass, digest, actor, layouts, n, out, starts):

    from experiments.task_difficulty.mass_sweep import (
        MassBranch, score as verified_score
    )

    from experiments.task_difficulty.unverified_faults import (
        score as actuator_score
    )

    for layout in layouts:

        path = (
            out / "raw" / who /
            f"m{mass}_l{layout}_n{n}_{digest}.csv"
        )

        if path.exists():
            rows = read(path)

        else:

            batch = MassBranch(layout, mass, n, 900)
            signature = batch.fingerprint()
            distances = batch.current_distance().tolist()

            if hasattr(batch.env, "close"):
                batch.env.close()

            del batch

            known = verified_score(
                actor, layout, n, mass, 900
            )

            partial = actuator_score(
                actor, layout, mass, n, 900
            )

            healthy = {
                r["scene"]: r["delivery_step"]
                for r in known
                if r["condition"] == "healthy"
            }

            victims = {
                r["scene"]: r["affected_first"]
                for r in known
                if r["condition"] == "single_150"
            }

            assert all(
                r["start_hash"] == signature
                for r in known + partial
            )

            assert len(known) == len(partial) == 4 * n

            assert all(
                r["delivery_step"] == healthy[r["scene"]]
                for r in partial
                if r["gain"] == 1.0
            )

            assert all(
                r["victim"] == victims[r["scene"]]
                for r in partial
            )

            rows = [
                dict(
                    policy=who,
                    mass=mass,
                    layout=layout,
                    scene=r["scene"],
                    condition=condition,
                    start_hash=signature,
                    checkpoint_sha256=digest,
                    initial_distance=distances[r["scene"]],
                    delivery_step=r["delivery_step"]
                )
                for condition, r in (
                    [(r["condition"], r) for r in known]
                    +
                    [
                        (f"gain_{r['gain']}", r)
                        for r in partial
                        if r["gain"] != 1.0
                    ]
                )
            ]

            write(path, rows)

        assert len(rows) == 7 * n

        assert {
            (r["condition"], int(r["scene"]))
            for r in rows
        } == {
            (condition, i)
            for condition in VERIFIED + ACTUATOR
            for i in range(n)
        }

        for r in rows:

            assert r["policy"] == who
            assert int(r["mass"]) == mass
            assert int(r["layout"]) == layout
            assert r["checkpoint_sha256"] == digest

            assert starts.setdefault(
                layout, r["start_hash"]
            ) == r["start_hash"]

            t = int(r["delivery_step"])

            assert 1 <= t <= 901

            yield (
                (layout,),
                "",
                int(r["scene"]),
                r["condition"],
                float(r["initial_distance"]),
                t
            )

        print(
            f"PASS {who} mass={mass} layout={layout}",
            flush=True
        )


def summarize(records):

    records = list(records)

    distances = defaultdict(dict)
    healthy = {}
    stats = defaultdict(list)

    for layout, noise, scene, condition, d, t in records:

        assert math.isfinite(d)

        assert distances[layout].setdefault(
            scene, d
        ) == d

        if condition == "healthy":

            key = layout, noise, scene

            assert key not in healthy

            healthy[key] = t

    near = {
        k: set(
            sorted(
                ds,
                key=lambda i: (ds[i], i)
            )[:len(ds) // 2]
        )
        for k, ds in distances.items()
    }

    for layout, noise, scene, condition, d, t in records:

        h = healthy[layout, noise, scene]

        v = (
            100 * (t <= 300),
            100 * (t <= 900),
            min(t, 900),
            min(t, 900) - min(h, 900),
            100 * ((h <= 300) - (t <= 300))
        )

        band = "near" if scene in near[layout] else "far"

        for group in ("all", band):

            stats[condition, group].append(v)

            if condition != "healthy":
                stats["all_faults", group].append(v)

    return {
        key: dict(
            episodes=len(v),
            **dict(zip(METRICS, map(mean, zip(*v))))
        )
        for key, v in stats.items()
    }


def report(out, scores, seeds, masses, mode):

    write(out / "by_seed.csv", scores)

    groups = defaultdict(list)
    index = {}

    for r in scores:

        k = r["mass"], r["condition"], r["distance"]

        groups[r["arm"], *k].append(r)
        index[r["arm"], r["seed"], *k] = r

    summary = [
        dict(
            arm=arm,
            mass=m,
            condition=c,
            distance=d,
            n_seeds=len(rs),
            episodes=sum(r["episodes"] for r in rs),
            **{
                k: mean(r[k] for r in rs)
                for k in METRICS
            }
        )
        for (arm, m, c, d), rs in sorted(groups.items())
    ]

    write(out / "arm_summary.csv", summary)

    contrasts = []

    for m, c, d in sorted({
        key[1:] for key in groups
    }):

        for metric in METRICS:

            vals = [
                index["mass", s, m, c, d][metric]
                -
                index["fixed", s, m, c, d][metric]
                for s in seeds
            ]

            if not metric.startswith("success"):
                vals = [-v for v in vals]

            avg = mean(vals)

            half = (
                2.776445 * stdev(vals) / math.sqrt(5)
                if len(vals) == 5
                else None
            )

            contrasts.append(dict(
                mass=m,
                condition=c,
                distance=d,
                metric=metric,
                n_seeds=len(vals),
                benefit=avg,
                low95=avg - half if half is not None else "",
                high95=avg + half if half is not None else ""
            ))

    write(out / "contrasts.csv", contrasts)

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    lookup = {
        (
            r["arm"],
            r["mass"],
            r["condition"],
            r["distance"]
        ): r
        for r in summary
    }

    def plot(filename, conditions, bands):

        fig, axes = plt.subplots(
            len(bands),
            2,
            figsize=(12, 4 * len(bands)),
            squeeze=False,
            constrained_layout=True
        )

        for band, row in zip(bands, axes):

            for arm, style in (
                ("baseline", ":"),
                ("fixed", "--"),
                ("mass", "-")
            ):

                for j, c in enumerate(conditions):

                    points = [
                        lookup[arm, m, c, band]
                        for m in masses
                    ]

                    for ax, metric in zip(
                        row,
                        ("success_300_pct", "fault_delay")
                    ):

                        if c == "healthy" and metric == "fault_delay":
                            continue

                        ax.plot(
                            masses,
                            [p[metric] for p in points],
                            style,
                            marker="o",
                            color=f"C{j}",
                            label=f"{arm}: {c}"
                        )

            row[0].set(
                ylim=(0, 100),
                ylabel="Delivery by 300 (%)",
                title=band
            )

            row[1].set(
                ylabel="Matched fault delay (actions)",
                title=band
            )

            row[1].axhline(
                0, color="gray", lw=0.8
            )

            for ax in row:

                ax.set(xlabel="Crate mass")
                ax.grid(alpha=0.2)
                ax.legend(fontsize=7, ncol=2)

        fig.savefig(out / filename, dpi=180)
        plt.close(fig)

    distance_effects = []

    for arm, m, c, d in sorted(lookup):

        if d == "near":

            near = lookup[arm, m, c, "near"]
            far = lookup[arm, m, c, "far"]

            distance_effects.append(dict(
                arm=arm,
                mass=m,
                condition=c,
                far_minus_near_delay=(
                    far["fault_delay"] - near["fault_delay"]
                ),
                far_minus_near_success_pp=(
                    far["success_300_pct"]
                    - near["success_300_pct"]
                )
            ))

    write(out / "distance_effects.csv", distance_effects)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4.5),
        constrained_layout=True
    )

    for ax, metric in zip(
        axes, ("success_300_pct", "fault_delay")
    ):

        for band in ("all", "near", "far"):

            rs = [
                r for r in contrasts
                if r["condition"] == "all_faults"
                and r["distance"] == band
                and r["metric"] == metric
            ]

            x = [r["mass"] for r in rs]
            y = [r["benefit"] for r in rs]

            if len(seeds) == 5:

                err = [
                    [
                        r["benefit"] - r["low95"]
                        for r in rs
                    ],
                    [
                        r["high95"] - r["benefit"]
                        for r in rs
                    ]
                ]

                ax.errorbar(
                    x, y,
                    yerr=err,
                    marker="o",
                    capsize=3,
                    label=band
                )

            else:

                ax.plot(
                    x, y, "o-", label=band
                )

        ax.axhline(0, color="gray", lw=0.8)

        ax.set(
            xlabel="Crate mass",
            ylabel=(
                "Benefit (percentage points)"
                if metric.startswith("success")
                else "Fault delay reduced (actions)"
            )
        )

        ax.legend()
        ax.grid(alpha=0.2)

    fig.savefig(
        out / "paired_benefit.png",
        dpi=180
    )

    plt.close(fig)

    if mode == "database":

        plot(
            "database_curves.png",
            ("healthy", "all_faults"),
            ("all", "near", "far")
        )

    else:

        plot(
            "verified_curves.png",
            VERIFIED,
            ("all",)
        )

        plot(
            "actuator_curves.png",
            ("healthy", *ACTUATOR),
            ("all",)
        )

        plot(
            "distance_curves.png",
            ("healthy", "single_150", *ACTUATOR),
            ("near", "far")
        )

    print(f"Analysis saved in {out}.")
    print("Positive contrast benefits favor mass training.")


def main():

    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument(
        "mode",
        choices=("database", "replay")
    )

    p.add_argument(
        "--pilot",
        action="store_true"
    )

    p.add_argument(
        "--episodes",
        type=int,
        default=200
    )

    a = p.parse_args()

    if a.episodes < 2 or (
        a.pilot and a.mode != "replay"
    ):
        p.error(
            "Use >=2 scenes, and --pilot only with replay."
        )

    audit()

    seeds = (201,) if a.pilot else SEEDS
    masses = (10, 30) if a.pilot else MASSES
    layouts = LAYOUTS[:1] if a.pilot else LAYOUTS
    n = 8 if a.pilot else a.episodes

    out = ROOT / (
        "test"
        if a.mode == "database"
        else "replay_pilot"
        if a.pilot
        else f"replay_n{n}"
    )

    manifest = [
        r for r in read(MANIFEST)
        if r["split"] == "test"
        and r["env"] == "open"
        and r["robots"] == "4"
    ]

    assert len(manifest) == 48

    jobs = [
        ("baseline", "baseline", "")
    ] + [
        (f"db_{arm}_s{s}", arm, s)
        for s in seeds
        for arm in ("fixed", "mass")
    ]

    if a.mode == "replay":

        import torch

        from transport.teacher_rollout import load_actor

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    starts = {}
    scores = []

    for who, arm, seed in jobs:

        run = Path("runs") / who
        digest = sha(run / "policy.pt")

        if a.mode == "replay":

            actor, cfg = load_actor(run, "cpu")

            assert cfg.n_agents == 4

        for mass in masses:

            records = (
                database_rows(
                    who, mass, digest, manifest, starts
                )
                if a.mode == "database"
                else replay_rows(
                    who, mass, digest, actor,
                    layouts, n, out, starts
                )
            )

            for (condition, distance), metrics in (
                summarize(records).items()
            ):

                scores.append(dict(
                    who=who,
                    arm=arm,
                    seed=seed,
                    mass=mass,
                    condition=condition,
                    distance=distance,
                    **metrics
                ))

    report(out, scores, seeds, masses, a.mode)


if __name__ == "__main__":
    main()
