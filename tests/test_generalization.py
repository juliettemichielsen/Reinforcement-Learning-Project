import math
import pytest

from analysis.generalization_analysis import (
    generalization_gap,
    transfer_retention
)
# Verify the absolute performance decrease.
def test_generalization_gap():

    assert generalization_gap(0.8, 0.6) == pytest.approx(0.2)
