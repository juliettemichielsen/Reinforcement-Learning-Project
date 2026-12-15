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
