# Verify that attention and GRU are compared on matched scenarios.
def test_gru_comparison(tmp_path):

    attention = pd.DataFrame({
        "id": ["a", "b"],
        "delivered": [0.8, 0.6],
        "fault_cost": [0.1, 0.2]
    })

    gru = pd.DataFrame({
        "id": ["a", "b"],
        "delivered": [0.6, 0.4],
        "fault_cost": [0.3, 0.4]
    })
      attention_path = tmp_path / "attention.csv"
    gru_path = tmp_path / "gru.csv"

    attention.to_csv(attention_path, index=False)
    gru.to_csv(gru_path, index=False)

    summary, paired = compare_attention_gru(
        attention_path,
        gru_path
    )

    assert summary["attention_success"] == pytest.approx(0.7)
    assert summary["gru_success"] == pytest.approx(0.5)
    assert summary["success_difference"] == pytest.approx(0.2)
    assert summary["fault_cost_reduction"] == pytest.approx(0.2)
    assert len(paired) == 2
