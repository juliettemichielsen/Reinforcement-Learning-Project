import torch

from analysis.attention_analysis import (
    faulty_attention_mass,
    attention_entropy
)
# One faulty robot out of four receives one quarter of uniform attention.
def test_faulty_attention_mass():

    weights = torch.full((4, 4, 4), 0.25)
    fault_mask = [1, 0, 0, 0]

    result = faulty_attention_mass(
        weights,
        fault_mask
    )

    torch.testing.assert_close(
        result,
        torch.tensor(0.25)
    )
# Uniform attention has maximum normalized entropy.
def test_uniform_entropy():

    weights = torch.full((4, 4, 4), 0.25)

    entropy = attention_entropy(weights)

    torch.testing.assert_close(
        entropy,
        torch.ones_like(entropy)
    )
# Fully concentrated attention has zero entropy.
def test_concentrated_entropy():

    weights = torch.zeros(4, 4, 4)
    weights[..., 0] = 1

    entropy = attention_entropy(weights)

    torch.testing.assert_close(
        entropy,
        torch.zeros_like(entropy)
    )
