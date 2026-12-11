"""Controlled fault curricula for dataset-based MAPPO."""

import random

ARMS = (
    "healthy",
    "matched",
    "standard",
    "forward",
    "reverse",
    "natural",
)


def mission_schedule(rows, arm, n_iters, seed):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")

    if n_iters <= 0 or n_iters % 4:
        raise ValueError("n_iters must be positive and divisible by 4")

    if any(row["split"] != "train" for row in rows):
        raise ValueError("Only training missions are allowed")

    healthy = [r for r in rows if r["faults"] == "healthy"]
    faulty = [r for r in rows if r["faults"] != "healthy"]

    if not healthy or not faulty:
        raise ValueError("Both healthy and faulty missions are required")

    rng = random.Random(seed)
    stage_size = n_iters // 4

    if arm == "natural":
        return [rng.choice(rows) for _ in range(n_iters)]

    if arm == "healthy":
        return [rng.choice(healthy) for _ in range(n_iters)]

    if arm == "standard":
        n_faulty = round(n_iters * 0.75)
        missions = (
            [rng.choice(faulty) for _ in range(n_faulty)]
            + [rng.choice(healthy) for _ in range(n_iters - n_faulty)]
        )
        rng.shuffle(missions)
        return missions

    stages = []

    for probability in (0.0, 0.25, 0.50, 0.75):
        n_faulty = round(stage_size * probability)

        stage = (
            [rng.choice(faulty) for _ in range(n_faulty)]
            + [rng.choice(healthy)
               for _ in range(stage_size - n_faulty)]
        )

        rng.shuffle(stage)
        stages.append(stage)

    if arm == "reverse":
        stages.reverse()

    missions = [row for stage in stages for row in stage]

    if arm == "matched":
        rng.shuffle(missions)

    return missions
