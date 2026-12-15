import numpy as np
import pytest

from analysis.statistical_analysis import paired_bootstrap


# Identical results must produce a zero difference.
def test_identical_results():

    results = paired_bootstrap(
        [1, 0, 1, 0],
        [1, 0, 1, 0]
    )

    assert results["mean_difference"] == 0
    assert results["ci_lower"] == 0
    assert results["ci_upper"] == 0


# A constant improvement must produce a constant confidence interval.
def test_constant_improvement():

    results = paired_bootstrap(
        [0, 0, 0, 0],
        [1, 1, 1, 1]
    )

    assert results["mean_difference"] == 1
    assert results["ci_lower"] == 1
    assert results["ci_upper"] == 1


# Verify the estimated difference for matched scenarios.
def test_paired_difference():

    baseline = [1, 0, 1, 0]
    experimental = [1, 1, 1, 0]

    results = paired_bootstrap(
        baseline,
        experimental,
        seed=42
    )

    np.testing.assert_allclose(
        results["mean_difference"],
        0.25
    )

    assert (
        results["ci_lower"]
        <= results["mean_difference"]
        <= results["ci_upper"]
    )


# Reject results that do not contain matched pairs.
def test_mismatched_results():

    with pytest.raises(ValueError):
        paired_bootstrap(
            [1, 0, 1],
            [1, 1]
        )


# Verify reproducibility with a fixed random seed.
def test_reproducibility():

    baseline = [1, 0, 1, 0]
    experimental = [1, 1, 0, 1]

    first = paired_bootstrap(
        baseline,
        experimental,
        seed=42
    )

    second = paired_bootstrap(
        baseline,
        experimental,
        seed=42
    )

    assert first == second
