import torch
from transport.uniform_attention_critic import UniformAttentionCritic


# Verify output dimensions for different team sizes.
def test_output_shape():
    model = UniformAttentionCritic(n_obs=11)

    observations = torch.randn(5, 4, 11)
    assert model(observations).shape == (5, 4, 1)

    observations = torch.randn(5, 8, 11)
    assert model(observations).shape == (5, 8, 1)


# Verify that every robot receives the same attention weight.
def test_uniform_weights():
    model = UniformAttentionCritic(n_obs=11, heads=4)

    for n_agents in (4, 8):
        observations = torch.randn(5, n_agents, 11)

        weights = model.get_attention_weights(observations)

        assert weights.shape == (5, 4, n_agents, n_agents)

        # Every attention probability must equal 1/N.
        expected = torch.full_like(weights, 1.0 / n_agents)

        torch.testing.assert_close(weights, expected)

        # Each row of the attention matrix must sum to one.
        torch.testing.assert_close(
            weights.sum(dim=-1),
            torch.ones_like(weights.sum(dim=-1))
        )


# Verify that all trainable parameters receive finite gradients.
def test_gradient_flow():
    model = UniformAttentionCritic(n_obs=11)
    observations = torch.randn(5, 4, 11)

    # Perform the forward pass.
    values = model(observations)

    # Construct a scalar loss and propagate gradients.
    loss = values.square().mean()
    loss.backward()

    # Verify gradient propagation through every parameter.
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
