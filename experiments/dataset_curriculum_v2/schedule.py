"""Paired mission schedules for curriculum learning V2."""

import random

ARMS = (
    "natural",
    "matched",
    "forward",
    "reverse",
    "optimized",
)

SEED_OFFSET = 1000


def mission_schedule(rows, arm, n_iters, seed):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")

    if n_iters <= 0 or n_iters % 4:
        raise ValueError("n_iters must be positive and divisible by 4")

    if any(r["split"] != "train" for r in rows):
        raise ValueError("Only training missions are allowed")

    healthy = [r for r in rows if r["faults"] == "healthy"]
    faulty = [r for r in rows if r["faults"] != "healthy"]

    if not healthy or not faulty:
        raise ValueError("Both healthy and faulty missions are required")

    rng = random.Random(seed)
    stage_size = n_iters // 4
    seed_base = SEED_OFFSET + seed * 100_000

    def occurrence(row, index):
        return dict(row, round_seed=seed_base + index + 1)

    if arm == "natural":
        return [
            occurrence(rng.choice(rows), i)
            for i in range(n_iters)
        ]

    forward_counts = [
        round(stage_size * p)
        for p in (0.0, 0.25, 0.50, 0.75)
    ]

    total_faulty = sum(forward_counts)
    total_healthy = n_iters - total_faulty

    faulty_pool = [
        occurrence(rng.choice(faulty), i)
        for i in range(total_faulty)
    ]

    healthy_pool = [
        occurrence(rng.choice(healthy), total_faulty + i)
        for i in range(total_healthy)
    ]

    if arm == "matched":
        missions = faulty_pool + healthy_pool
        rng.shuffle(missions)
        return missions

    if arm == "optimized":
        counts = [
            round(stage_size * p)
            for p in (0.15, 0.30, 0.45, 0.60)
        ]
        counts[-1] += total_faulty - sum(counts)
    else:
        counts = forward_counts

    stages = []
    fi = hi = 0

    for nf in counts:
        nh = stage_size - nf

        stage = (
            faulty_pool[fi:fi + nf]
            + healthy_pool[hi:hi + nh]
        )

        fi += nf
        hi += nh

        rng.shuffle(stage)
        stages.append(stage)

    if arm == "reverse":
        stages.reverse()

    missions = [row for stage in stages for row in stage]

    assert len(missions) == n_iters
    assert fi == total_faulty
    assert hi == total_healthy

    return missions
