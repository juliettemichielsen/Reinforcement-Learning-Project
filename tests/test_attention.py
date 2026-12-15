import torch

from transport.attention_critic import AttentionCritic
# Verify that the critic supports different team sizes and batch dimensions.
def test_output_shape():
  model = AttentionCritic(n_obs=11)
