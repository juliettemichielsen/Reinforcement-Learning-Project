import numpy as np
import pytest

from analysis.fault_analysis import (
    success_rate,
    fault_cost,
    performance_retention
)
# Verify the fraction of successful missions.
def test_success_rate():

    assert success_rate([1, 1, 0, 0]) == 0.5
# Verify the performance decrease across matched missions.
def test_fault_cost():

    healthy = [1, 1, 1, 1]
    faulted = [1, 0, 1, 0]

    assert fault_cost(healthy, faulted) == 0.5
# Verify the fraction of healthy performance retained.
def test_retention():

    assert performance_retention(
        [1, 1, 1, 1],
        [1, 0, 1, 0]
    ) == 0.5

# Verify that mismatched scenario arrays are rejected.
def test_invalid_pairs():

    with pytest.raises(ValueError):
        fault_cost([1, 1], [0])
# Verify that zero healthy performance is handled correctly.
def test_zero_baseline():

    assert np.isnan(
        performance_retention([0, 0], [0, 1])
    )
