import torch
from torch import nn
# Define a centralized critic that uses attention across robots.
class AttentionCritic(nn.Module):
def __init__(self, n_obs, hidden=256, embed=64, heads=4):
        super().__init__()
# Store the embedding dimension for reshaping observations.
        self.embed_dim = embed
 # Project each robot's observation into a shared feature space.
        self.embed = nn.Sequential(
            nn.Linear(n_obs, embed),
            nn.Tanh()
        )
  # Learn relationships between the observations of different robots.
        self.attention = nn.MultiheadAttention(
            embed_dim=embed,
            num_heads=heads,
            batch_first=True
        )
# Normalize the combined observation and attention features.
        self.norm = nn.LayerNorm(embed)
 # Estimate the team value from the combined robot features.
        self.value = nn.Sequential(
            nn.Linear(embed, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )
  # Calculate the centralized value from joint robot observations.
    def forward(self, observation):
            # Determine the number of robots in the current team.
        n_agents = observation.shape[-2]
          # Store the original batch dimensions.
        batch_shape = observation.shape[:-2]
         # Encode each robot's observation.
        x = self.embed(observation)
  # Combine the batch dimensions for multi-head attention.
        x = x.reshape(-1, n_agents, self.embed_dim)
 # Use the robot embeddings as queries, keys and values.
        context, _ = self.attention(
            x, x, x,
            need_weights=False
        )

   # Preserve the original features through a residual connection.
        x = self.norm(x + context)
             # Combine information from all robots into one team representation.
        team_features = x.mean(dim=1)
            # Estimate the expected future team return.
        team_value = self.value(team_features)
 # Assign the shared value to every robot.
        values = team_value.unsqueeze(1).expand(
            -1, n_agents, -1
        )
            
        # Restore the original batch dimensions.
        return values.reshape(*batch_shape, n_agents, 1)
 # Return attention weights for analysis without updating the model.
    @torch.no_grad()
    def get_attention_weights(self, observation):
        n_agents = observation.shape[-2]
        batch_shape = observation.shape[:-2]
# Encode observations using the trained embedding network.
        x = self.embed(observation)
        x = x.reshape(-1, n_agents, self.embed_dim)

# Keep the attention weights of each head separately.
        _, weights = self.attention(
            x, x, x,
            need_weights=True,
            average_attn_weights=False
        )
# Return one attention matrix per head and observation batch.
        return weights.reshape(
            *batch_shape,
            self.attention.num_heads,
            n_agents,
            n_agents
        )
