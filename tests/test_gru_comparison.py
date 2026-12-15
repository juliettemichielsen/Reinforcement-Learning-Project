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

  
