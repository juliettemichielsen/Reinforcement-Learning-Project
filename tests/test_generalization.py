import math
import pytest

from analysis.generalization_analysis import (
    generalization_gap,
    transfer_retention
)
# Verify the absolute performance decrease.
def test_generalization_gap():

    assert generalization_gap(0.8, 0.6) == pytest.approx(0.2)
# Verify the fraction of performance retained.
def test_transfer_retention():

    assert transfer_retention(0.8, 0.6) == pytest.approx(0.75)
# Verify that improved transfer performance is preserved.
def test_improved_transfer():

    assert generalization_gap(0.5, 0.7) == pytest.approx(-0.2)
# Verify that a zero reference does not cause division by zero.
def test_zero_reference():

    assert math.isnan(transfer_retention(0, 0.5))
