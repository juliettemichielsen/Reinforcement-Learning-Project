import torch
from torch import nnv
from transport.attention_critic import AttentionCritic


# Replace learned attention weights with equal weights.
class UniformAttentionCritic(AttentionCritic):
  def __init__(self, n_obs, hidden=256, embed=64, heads=4):
        super().__init__(n_obs, hidden, embed, heads)
# Store the number of heads for attention analysis.
        self.heads = heads
 # Remove the learned query and key projections.
        del self.attention
 # Preserve trainable value and output transformations.
        self.value_projection = nn.Linear(embed, embed)
        self.output_projection = nn.Linear(embed, embed)
  # Calculate the team value using equal attention across robots.
    def forward(self, observation):
n_agents = observation.shape[-2]
        batch_shape = observation.shape[:-2]
# Encode the individual robot observations.
        x = self.embed(observation)
        x = x.reshape(-1, n_agents, self.embed_dim)
  # Transform the encoded observations into value features.
        projected = self.value_projection(x)
 # Averaging is equivalent to assigning each robot weight 1/N.
        context = projected.mean(dim=1, keepdim=True)
 # Give every robot the same aggregated context.
        context = context.expand(-1, n_agents, -1)
        context = self.output_projection(context)
  # Keep the same residual and normalization operations.
        x = self.norm(x + context)

        # Estimate the shared team value.
        team_value = self.value(x.mean(dim=1))

        values = team_value.unsqueeze(1).expand(
            -1, n_agents, -1
        )
  return values.reshape(*batch_shape, n_agents, 1)
 # Return the fixed attention matrix for verification.
    @torch.no_grad()
    def get_attention_weights(self, observation):
       n_agents = observation.shape[-2]
        batch_shape = observation.shape[:-2]
 # Every robot receives exactly the same attention weight.
        return observation.new_full(
            (*batch_shape, self.heads, n_agents, n_agents),
            1.0 / n_agents
        )
