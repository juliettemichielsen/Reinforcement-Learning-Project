import matplotlib

# Use a noninteractive backend so tests can run without a display.
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from analysis.plot_results import (
    plot_model_comparison,
    get_fault_type
)

from analysis.plot_trajectory_heatmaps import average_window


# Verify that the database fault descriptions are classified correctly.
def test_fault_types():

    assert get_fault_type("healthy") == "Healthy"

    assert get_fault_type(
        "frozen|closest|contact|perm"
    ) == "Frozen"

    assert get_fault_type(
        "frozen|closest|contact|perm;"
        "random|farthest|contact|perm"
    ) == "Multiple faults"


# Verify that the plotting function creates an output image.
def test_model_plot(tmp_path):

    results = pd.DataFrame({
        "model": [
            "standard",
            "standard",
            "attention",
            "attention"
        ],
        "training_seed": [0, 1, 0, 1],
        "delivered": [0.4, 0.5, 0.7, 0.8]
    })

    output = tmp_path / "comparison.png"

    plot_model_comparison(
        results,
        "delivered",
        "Success rate",
        output
    )

    assert output.exists()
    assert output.stat().st_size > 0


# Verify that averaging preserves the robot matrix dimensions.
def test_average_attention_window():

    attention = np.full(
        (20, 4, 4, 4),
        0.25
    )

    matrix = average_window(
        attention,
        0,
        10
    )

    assert matrix.shape == (4, 4)

    np.testing.assert_allclose(
        matrix,
        np.full((4, 4), 0.25)
    )
