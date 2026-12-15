import torch
import pytest
from transport.critic_factory import make_experimental_critic
# Run the same interface test for every experimental critic.
@pytest.mark.parametrize(
    "critic_type",
    ["attention", "uniform", "matched_mlp"]
