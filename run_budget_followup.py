"""Reconstruct the original training trajectory and extend it to twice the budget."""
import argparse

from run_position_study import ARMS, ITERATIONS, OUTPUT, SEEDS, train

EXTENDED = OUTPUT / "budget_3m"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    arm = parser.parse_args().arm
    EXTENDED.mkdir(exist_ok=True)
    for seed in SEEDS:
        train(arm, seed, output=EXTENDED, iterations=2 * ITERATIONS, save_at_iter=ITERATIONS)
