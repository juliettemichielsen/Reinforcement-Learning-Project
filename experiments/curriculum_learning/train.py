"""Reproduce the final curriculum learning experiment."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ARMS = {
    "healthy": ["--episode_fault_prob", "0"],
    "matched": ["--episode_fault_prob", "0.375"],
    "standard": ["--episode_fault_prob", "0.75"],
    "curriculum": [
        "--fault_curriculum", "0", "0.25", "0.50", "0.75"
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[201, 202, 203, 204, 205])
    parser.add_argument("--arms", nargs="+",
                        choices=ARMS, default=list(ARMS))
    args = parser.parse_args()

    for seed in args.seeds:
        for arm in args.arms:
            name = f"{arm}_full_s{seed}"
            dest = ROOT / "runs" / name

            if dest.exists():
                raise FileExistsError(
                    f"{dest} already exists; refusing to overwrite"
                )

            cmd = [
                sys.executable, "-m", "transport.train",
                "--device", args.device,
                "--fault_mode", "balanced",
                "--burst_faults",
                *ARMS[arm],
                "--critic_focal",
                "--init_actor", "runs/baseline/policy.pt",
                "--n_iters", "300",
                "--num_envs", "100",
                "--frames_per_batch", "10000",
                "--minibatch_size", "1000",
                "--num_epochs", "8",
                "--lr", "0.0001",
                "--seed", str(seed),
                "--run_name", name,
            ]

            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
