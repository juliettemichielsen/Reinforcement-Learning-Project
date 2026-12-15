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
