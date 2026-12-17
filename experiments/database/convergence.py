"""Statistical convergence detection across independent training seeds."""

import numpy as np
from scipy.stats import t

TOLERANCE = 0.02
CONFIDENCE = 0.95
MIN_FRAMES = 8_000_000
LONG_WINDOW = 13


def paired_interval(differences):
    """Paired Student-t confidence interval across seeds."""

    d = np.asarray(differences, dtype=float)

    if len(d) < 3 or not np.isfinite(d).all():
        raise ValueError("Need at least three finite paired differences")

    mean = d.mean()
    se = d.std(ddof=1) / np.sqrt(len(d))
    critical = t.ppf(
        (1 + CONFIDENCE) / 2,
        df=len(d) - 1
    )

    lower = mean - critical * se
    upper = mean + critical * se

    return {
        "mean": float(mean),
        "lower": float(lower),
        "upper": float(upper),
        "stable": bool(
            lower >= -TOLERANCE
            and upper <= TOLERANCE
        )
    }


def check(curves, frames):
    """Curves have shape (seeds, evaluation checkpoints)."""

    curves = np.asarray(curves, dtype=float)

    if curves.ndim != 2 or curves.shape[0] != 3:
        raise ValueError("Expected three seed trajectories")

    if (
        frames < MIN_FRAMES
        or curves.shape[1] < LONG_WINDOW + 1
    ):
        return {
            "eligible": False,
            "stable": False
        }

    short_delta = (
        curves[:, -4:].mean(axis=1)
        - curves[:, -8:-4].mean(axis=1)
    )

    long_delta = (
        curves[:, -1]
        - curves[:, -(LONG_WINDOW + 1)]
    )

    short = paired_interval(short_delta)
    long = paired_interval(long_delta)

    return {
        "eligible": True,
        "frames": int(frames),
        "success_mean": float(curves[:, -1].mean()),
        "short": short,
        "long": long,
        "stable": short["stable"] and long["stable"]
    }


if __name__ == "__main__":

    # Stable performance should pass.
    stable = np.full((3, 30), 0.60)
    assert check(stable, 9_504_000)["stable"]

    # Improving performance should not pass.
    improving = np.tile(
        np.linspace(0.1, 0.8, 30),
        (3, 1)
    )
    assert not check(improving, 9_504_000)["stable"]

    # High uncertainty should not pass.
    result = paired_interval([0.01, -0.05, 0.06])
    assert not result["stable"]

    # Insufficient training should not pass.
    assert not check(stable, 1_000_000)["stable"]

    print("PASS: all four convergence tests")
