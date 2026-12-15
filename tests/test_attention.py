import torch
from transport.attention_critic import AttentionCritic


# Verify output dimensions for different batch and team sizes.
def test_output_shape():
    model = AttentionCritic(n_obs=11)

    observations = torch.randn(7, 4, 11)
    assert model(observations).shape == (7, 4, 1)

    observations = torch.randn(2, 3, 8, 11)
    assert model(observations).shape == (2, 3, 8, 1)


# Verify that robot ordering does not affect the team value.
def test_permutation_invariance():
    torch.manual_seed(0)

    model = AttentionCritic(n_obs=11)
    observations = torch.randn(5, 4, 11)

    permutation = torch.tensor([2, 0, 3, 1])

    original = model(observations)
    permuted = model(observations[:, permutation, :])

    torch.testing.assert_close(
        original,
        permuted,
        atol=1e-6,
        rtol=1e-5
    )


# Verify that all trainable parameters receive finite gradients.
def test_gradient_flow():
    model = AttentionCritic(n_obs=11)
    observations = torch.randn(5, 4, 11)

    values = model(observations)
    loss = values.square().mean()

    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


# Verify the dimensions and normalization of attention weights.
def test_attention_weights():
    model = AttentionCritic(n_obs=11, heads=4)
    observations = torch.randn(5, 8, 11)

    weights = model.get_attention_weights(observations)

    # Dimensions: batch, heads, queries, keys.
    assert weights.shape == (5, 4, 8, 8)

    # Attention probabilities must be nonnegative.
    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()

    # Each query's attention probabilities must sum to one.
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones_like(weights.sum(dim=-1)),
        atol=1e-6,
        rtol=1e-5
    )
