import torch

from transport.attention_critic import AttentionCritic
from transport.matched_mlp_critic import (
    MatchedMLPCritic,
    count_parameters
)
# Verify that the two critics have approximately equal capacity.
def test_parameter_matching():
