import torch

from transport.attention_critic import AttentionCritic
# Verify that the critic supports different team sizes and batch dimensions.
def test_output_shape():
  model = AttentionCritic(n_obs=11)
  for shape in [(7, 4, 11), (2, 3, 8, 11)]:
      observations = torch.randn(*shape)
      values = model(observations)
  # Expect one scalar value per robot.
        assert values.shape == (*shape[:-1], 1)
# Verify that changing robot order does not change the team value.
def test_permutation_invariance():
 model = AttentionCritic(n_obs=11)
    model.eval()
observations = torch.randn(5, 4, 11)
# Calculate values using the original robot order.
    original = model(observations)
 # Calculate values after randomly reordering the robots.
    permutation = torch.randperm(4)
    reordered = model(observations[:, permutation, :])
# Compare the corresponding values.
    torch.testing.assert_close(
        reordered,
        original[:, permutation, :],
        atol=1e-6,
        rtol=1e-5
    )

# Verify that gradients propagate through the entire critic.
def test_gradient_flow():
    model = AttentionCritic(n_obs=11)
    observations = torch.randn(5, 4, 11)

    # Construct a simple differentiable loss.
    loss = model(observations).square().mean()
# Calculate gradients for all trainable parameters.
    loss.backward()

    for parameter in model.parameters():
 # Check that the gradient contains no NaN or infinite values.
    assert torch.isfinite(parameter.grad).all()
# Verify that the attention weights have the expected dimensions.
def test_attention_weights():
 model = AttentionCritic(n_obs=11, heads=4)
    observations = torch.randn(5, 8, 11)
  weights = model.get_attention_weights(observations)
   # Expect batch, attention head, query robot and key robot.
    assert weights.shape == (5, 4, 8, 8)

    # Attention weights must sum to one across the key robots.
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones_like(weights.sum(dim=-1))
    )
  # Attention probabilities cannot be negative.
    assert (weights >= 0).all()
