import torch

from transport.attention_critic import AttentionCritic
from transport.matched_mlp_critic import (
    MatchedMLPCritic,
    count_parameters
)
# Verify that the two critics have approximately equal capacity.
def test_parameter_matching():
  attention = AttentionCritic(n_obs=11)
    mlp = MatchedMLPCritic(
        n_obs=11,
        n_agents=4
    )
 target = count_parameters(attention)
    actual = count_parameters(mlp)
 # Allow a maximum difference of two percent.
    relative_error = abs(actual - target) / target
 assert relative_error <= 0.02
 print("Attention parameters:", target)
    print("MLP parameters:", actual)
# Verify that the MLP produces one value per robot.
def test_output_shape():

    for n_agents in [4, 8]:
         model = MatchedMLPCritic(
            n_obs=11,
            n_agents=n_agents
        )
     observations = torch.randn(5, n_agents, 11)

        assert model(observations).shape == (5, n_agents, 1)
# Verify that all MLP parameters receive finite gradients.
def test_gradient_flow():

    model = MatchedMLPCritic(
        n_obs=11,
        n_agents=4
    )
observations = torch.randn(5, 4, 11)
model(observations).square().mean().backward()
for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
