import pandas as pd
import pytest

from analysis.compare_critics import pair_results


# Generate synthetic evaluation results.
def make_results():

    baseline = pd.DataFrame({
        "id": ["a", "b"],
        "delivered": [0.5, 0.6],
        "fault_cost": [0.4, 0.3]
    })

    experimental = pd.DataFrame({
        "id": ["a", "b"],
        "delivered": [0.8, 0.7],
        "fault_cost": [0.2, 0.1]
    })

    return baseline, experimental


# Verify the calculation of success improvements.
def test_success_gain():

    baseline, experimental = make_results()

    paired = pair_results(baseline, experimental)

    assert len(paired) == 2

    assert paired["success_gain"].mean() == pytest.approx(0.2)


# Verify the calculation of fault cost reductions.
def test_fault_cost_reduction():

    baseline, experimental = make_results()

    paired = pair_results(baseline, experimental)

    assert paired["fault_cost_reduction"].mean() == pytest.approx(0.2)


# Verify that scenarios are matched by ID rather than row order.
def test_scenario_alignment():

    baseline, experimental = make_results()

    experimental = experimental.iloc[::-1].reset_index(drop=True)

    paired = pair_results(baseline, experimental)

    gains = paired.set_index("id")["success_gain"]

    assert gains["a"] == pytest.approx(0.3)
    assert gains["b"] == pytest.approx(0.1)


# Reject comparisons between different scenario sets.
def test_mismatched_scenarios():

    baseline, experimental = make_results()

    experimental.loc[1, "id"] = "c"

    with pytest.raises(ValueError):
        pair_results(baseline, experimental)
