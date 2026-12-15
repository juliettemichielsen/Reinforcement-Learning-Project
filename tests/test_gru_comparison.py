import pandas as pd
import pytest

from analysis.compare_gru import compare_attention_gru


# Verify that attention and GRU are compared on matched scenarios.
def test_gru_comparison(tmp_path):

    # Simulate evaluation results for Attention-MAPPO.
    attention = pd.DataFrame({
        "id": ["a", "b"],
        "delivered": [0.8, 0.6],
        "fault_cost": [0.1, 0.2]
    })

    # Simulate evaluation results for GRU-MAPPO.
    gru = pd.DataFrame({
        "id": ["a", "b"],
        "delivered": [0.6, 0.4],
        "fault_cost": [0.3, 0.4]
    })

    # Define temporary paths for the evaluation results.
    attention_path = tmp_path / "attention.csv"
    gru_path = tmp_path / "gru.csv"

    # Save both sets of results.
    attention.to_csv(attention_path, index=False)
    gru.to_csv(gru_path, index=False)

    # Compare the architectures on identical scenarios.
    summary, paired = compare_attention_gru(
        attention_path,
        gru_path
    )

    # Verify the average success rates.
    assert summary["attention_success"] == pytest.approx(0.7)
    assert summary["gru_success"] == pytest.approx(0.5)

    # Verify the improvement in success rate.
    assert summary["success_difference"] == pytest.approx(0.2)

    # Verify the reduction in fault cost.
    assert summary["fault_cost_reduction"] == pytest.approx(0.2)

    # Verify that both matched scenarios are retained.
    assert len(paired) == 2
