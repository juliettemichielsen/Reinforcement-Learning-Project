import numpy as np

from analysis.analyze_trajectory import (
    compute_entropy,
    compute_fault_attention
)
# Verify that uniform attention has maximum normalized entropy.
def test_uniform_entropy():

    attention = np.full(
        (10, 4, 4, 4),
        0.25
    )

    entropy = compute_entropy(attention)

    np.testing.assert_allclose(
        entropy,
        np.ones(10)
    )
