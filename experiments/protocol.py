"""Fixed training budgets, layout bank and output conventions for the paper experiment."""
import csv
import json
import math
import statistics
from itertools import product
from pathlib import Path

from transport.maneuver_demos import DEMO_FRAMES
from transport.position_teacher import BURST_LENGTH

ROOT = Path(__file__).resolve().parents[1]
PARENTS = ROOT / "position_study/budget_3m"
STUDY = ROOT / "position_study/demonstrations"
ARMS = ("ordinary", "demonstrated")
SEEDS = (201, 202, 203, 204, 205)
LAYOUT_SEEDS = (731407, 731417)
EPISODES = 200
HORIZON = 300
PRIMARY = ("adversarial", 0)
CONDITIONS = [("clean", 0), *product(("frozen", "random", "adversarial"), (0, BURST_LENGTH))]
TOTAL_FRAMES = 600_000
FRAMES_PER_BATCH = 10_000


def ppo_iterations(arm):
    return {"ordinary": TOTAL_FRAMES, "demonstrated": TOTAL_FRAMES - DEMO_FRAMES}[arm] // FRAMES_PER_BATCH


def validated_run_config(run, seed, arm):
    """Accept completed checkpoints only when their logs match the study protocol."""
    config = json.loads((run / "config.json").read_text())
    iterations = ppo_iterations(arm)
    with (run / "log.csv").open(newline="") as stream:
        frames = [int(row["frames"]) for row in csv.DictReader(stream)]
    if frames != list(range(FRAMES_PER_BATCH, (iterations + 1) * FRAMES_PER_BATCH, FRAMES_PER_BATCH)):
        raise ValueError(f"Incomplete training log in {run}")
    expected = {
        "seed": seed + 10_000, "fault_hint": "type_side", "fault_mode": "balanced",
        "n_iters": iterations, "frames_per_batch": FRAMES_PER_BATCH, "num_epochs": 8, "lr": 0.0001,
    }
    if any(config.get(key) != value for key, value in expected.items()) or not (run / "policy.pt").is_file():
        raise ValueError(f"Checkpoint does not match the study protocol in {run}")
    parent = PARENTS / f"type_side_s{seed}" / "policy.pt"
    bank = STUDY / f"examples_s{seed}.pt" if arm == "demonstrated" else None
    source = (ROOT / config["demonstrations"]).resolve() if config["demonstrations"] else None
    if (ROOT / config["init_actor"]).resolve() != parent or source != bank:
        raise ValueError(f"Unexpected initialization or demonstration source in {run}")
    return config


# Two-sided 95% Student t critical value for the five planned training pairs.
T975_DF4 = 2.7764451051977987


def interval(values):
    if len(values) != len(SEEDS):
        raise ValueError("Expected one contrast for every training seed")
    mean = statistics.mean(values)
    half = T975_DF4 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
