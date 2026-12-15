# Verify that the uniform critic returns the correct value dimensions.
def test_output_shape():

    model = UniformAttentionCritic(n_obs=11)
    observations = torch.randn(5, 8, 11)
 assert model(observations).shape == (5, 8, 1)
