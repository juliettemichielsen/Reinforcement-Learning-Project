"""Construct fixed development panels for convergence evaluation."""

import csv
import random
from collections import Counter
from pathlib import Path

from transport.database import read_manifest

ROOT = Path("results/dataset_curriculum_v3")
MANIFEST = "results/database/manifest.csv"

FAULT_TYPES = (
    "frozen",
    "random",
    "adversarial",
    "partial",
)


def main():
    panel = []

    for robots in (4, 8):
        rng = random.Random(20261213)

        rows = read_manifest(
            MANIFEST,
            split="dev",
            env="doorway",
            robots=str(robots),
        )

        healthy = sorted(
            (r for r in rows if r["faults"] == "healthy"),
            key=lambda r: r["id"],
        )

        selected = rng.sample(healthy, 4)

        for fault_type in FAULT_TYPES:
            candidates = sorted(
                (
                    r for r in rows
                    if r["faults"].startswith(fault_type + "|")
                    and "+" not in r["faults"]
                ),
                key=lambda r: r["id"],
            )

            assert len(candidates) >= 2
            selected.extend(rng.sample(candidates, 2))

        assert len(selected) == 12
        assert len({r["id"] for r in selected}) == 12
        assert all(r["split"] == "dev" for r in selected)

        panel.extend(selected)

        print(f"\nTeam size: {robots}")

        for row in selected:
            print(row["id"])

        print(Counter(
            r["faults"].split("|")[0]
            for r in selected
        ))

    ROOT.mkdir(parents=True, exist_ok=True)

    with (ROOT / "dev_panel.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(panel[0]))
        writer.writeheader()
        writer.writerows(panel)

    print(f"\nSaved {len(panel)} fixed development missions")


if __name__ == "__main__":
    main()
