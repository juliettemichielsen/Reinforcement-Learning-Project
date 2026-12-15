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
# Verify that fully concentrated attention has zero entropy.
def test_concentrated_entropy():

    attention = np.zeros((10, 4, 4, 4))

    attention[..., 0] = 1

    np.testing.assert_allclose(
        compute_entropy(attention),
        np.zeros(10)
    )


# Verify that a fault is counted only after it starts.
def test_fault_activation():

    attention = np.full(
        (3, 4, 4, 4),
        0.25
    )

    trigger_steps = np.array([
        [-1],
        [1],
        [1]
    ])

    fault_robots = np.array([
        [-1],
        [0],
        [0]
    ])

    mass, reference = compute_fault_attention(
        attention,
        trigger_steps,
        fault_robots
    )

    expected = [0, 0.25, 0.25]

    np.testing.assert_allclose(mass, expected)
    np.testing.assert_allclose(reference, expected)
# Verify that the same faulty robot is not counted twice.
def test_duplicate_fault_robot():

    attention = np.full(
        (1, 4, 4, 4),
        0.25
    )

    mass, reference = compute_fault_attention(
        attention,
        np.array([[0, 0]]),
        np.array([[1, 1]])
    )

    np.testing.assert_allclose(mass, [0.25])
    np.testing.assert_allclose(reference, [0.25])

