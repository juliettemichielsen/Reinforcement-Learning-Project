import torch
from torch import nn
from transport.attention_critic import AttentionCritic


# Replace learned attention weights with equal weights.
class UniformAttentionCritic(AttentionCritic):

    def __init__(self, n_obs, hidden=256, embed=64, heads=4):
        super().__init__(n_obs, hidden, embed, heads)

        # Store the number of heads for attention analysis.
        self.heads = heads

        # Remove the learned attention module.
        del self.attention

        # Preserve trainable value and output transformations.
        self.value_projection = nn.Linear(embed, embed)
        self.output_projection = nn.Linear(embed, embed)

    def forward(self, observation):

        # Extract the team size and batch dimensions.
        n_agents = observation.shape[-2]
        batch_shape = observation.shape[:-2]

        # Encode individual robot observations.
        x = self.embed(observation)
        x = x.reshape(-1, n_agents, self.embed_dim)

        # Transform observations into value features.
        projected = self.value_projection(x)

        # Averaging assigns every robot a weight of 1/N.
        context = projected.mean(dim=1, keepdim=True)

        # Give every robot the same aggregated context.
        context = context.expand(-1, n_agents, -1)
        context = self.output_projection(context)

        # Preserve the residual connection and normalization.
        x = self.norm(x + context)

        # Estimate the shared team value.
        team_value = self.value(x.mean(dim=1))

        # Assign the shared value to every robot.
        values = team_value.unsqueeze(1).expand(
            -1, n_agents, -1
        )

        # Restore the original batch dimensions.
        return values.reshape(*batch_shape, n_agents, 1)

    @torch.no_grad()
    def get_attention_weights(self, observation):

        n_agents = observation.shape[-2]
        batch_shape = observation.shape[:-2]

        # Return fixed and equal attention probabilities.
        return observation.new_full(
            (*batch_shape, self.heads, n_agents, n_agents),
            1.0 / n_agents
        )
