import torch

from transport.attention_critic import AttentionCritic
from transport.matched_mlp_critic import (
    MatchedMLPCritic,
    count_parameters
)


# Verify that the parameter counts differ by less than 2%.
def test_parameter_matching():

    for n_agents in (4, 8):

        attention = AttentionCritic(n_obs=11)

        matched = MatchedMLPCritic(
            n_obs=11,
            n_agents=n_agents
        )

        attention_count = count_parameters(attention)
        matched_count = count_parameters(matched)

        # Calculate the relative parameter-count difference.
        relative_error = (
            abs(matched_count - attention_count)
            / attention_count
        )

        assert relative_error < 0.02


# Verify output dimensions for different team sizes.
def test_output_shape():

    for n_agents in (4, 8):

        model = MatchedMLPCritic(
            n_obs=11,
            n_agents=n_agents
        )

        observations = torch.randn(5, n_agents, 11)

        values = model(observations)

        assert values.shape == (5, n_agents, 1)


# Verify that all trainable parameters receive finite gradients.
def test_gradient_flow():

    model = MatchedMLPCritic(
        n_obs=11,
        n_agents=4
    )

    observations = torch.randn(5, 4, 11)

    # Perform the forward pass.
    values = model(observations)

    # Construct a scalar loss and perform backpropagation.
    loss = values.square().mean()
    loss.backward()

    # Check every trainable parameter.
    for name, parameter in model.named_parameters():

        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
