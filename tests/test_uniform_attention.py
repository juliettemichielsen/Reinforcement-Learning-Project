# Verify that the uniform critic returns the correct value dimensions.
def test_output_shape():

    model = UniformAttentionCritic(n_obs=11)
    observations = torch.randn(5, 8, 11)
 assert model(observations).shape == (5, 8, 1)
# Verify that all remaining trainable parameters receive gradients.
def test_gradient_flow():
 model = UniformAttentionCritic(n_obs=11)
    observations = torch.randn(5, 4, 11)
  for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
