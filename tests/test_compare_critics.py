import pandas as pd
import pytest

from analysis.compare_critics import pair_results
# Create two synthetic evaluations with matching scenario IDs.
def make_results():

    baseline = pd.DataFrame({
        "id": ["scenario_1", "scenario_2"],
        "delivered": [0.5, 0.4],
        "fault_cost": [0.4, 0.3]
    })
 experimental = pd.DataFrame({
        "id": ["scenario_1", "scenario_2"],
        "delivered": [0.8, 0.6],
        "fault_cost": [0.1, 0.2]
    })
return baseline, experimental


# Verify that the performance improvement is calculated correctly.
def test_success_gain():
     baseline, experimental = make_results()

    paired = pair_results(baseline, experimental)

    assert paired["success_gain"].mean() == pytest.approx(0.25)


# Verify that reduced fault cost is reported as an improvement.
def test_fault_cost_reduction():
     baseline, experimental = make_results()

    paired = pair_results(baseline, experimental)

    assert paired["fault_cost_reduction"].mean() == pytest.approx(0.2)
# Verify that scenario order does not affect the comparison.
def test_scenario_order():

    baseline, experimental = make_results()

    experimental = experimental.iloc[::-1]

    paired = pair_results(baseline, experimental)

    assert paired["success_gain"].mean() == pytest.approx(0.25)

# Reject models evaluated on different scenarios.
def test_mismatched_scenarios():

    baseline, experimental = make_results()

    with pytest.raises(ValueError):
        pair_results(baseline, experimental.iloc[:1])
