"""Verify the GCP-to-local transfer using a digest per artifact."""

import argparse
import hashlib
from pathlib import Path


def items():
    root = Path("results/handoff")
    for folder in ("models", "scores", "screen", "demonstrations", "logs"):
        yield from sorted(
            f for f in (root / folder).rglob("*") if f.is_file() and not f.name.startswith(".")
        )
    for file in ["contact_dev.csv", "ablation_dev.csv", "planner_masks.csv"]:
        yield root / file
    yield Path("runs/baseline/policy.pt")
    yield Path("results/database/manifest.csv")
    for p in sorted(Path("runs").glob("k_*_plain_s[0-4]")):
        if p.name.startswith(("k_corner_r4_", "k_doorway_r8_")):
            yield p / "policy.pt"
            if p.name[-1] in "34":
                for f in ["log.csv", "config.json", "missions.csv", "policy_best.pt", "DONE"]:
                    yield p / f


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    file = Path("results/handoff/gcp.sha256")
    if args.record:
        with file.open("w") as out:
            for p in items():
                print(hashlib.sha256(p.read_bytes()).hexdigest(), p, sep="  ", file=out)
    else:
        lines = file.read_text().splitlines()
        bad = []
        for line in lines:
            expected, path = line.split("  ", 1)
            p = Path(path)
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
                bad.append(str(p))
        if bad:
            raise RuntimeError(f"{len(bad)} missing or different files including {bad[:5]}")
        print("Verified", len(lines), "GCP files")
