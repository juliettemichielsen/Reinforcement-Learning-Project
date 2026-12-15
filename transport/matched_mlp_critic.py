import torch
from torch import nn
from transport.attention_critic import AttentionCritic
 # Count the number of parameters updated during training.
def count_parameters(model):
return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
# Define a centralized critic without an attention mechanism.
class MatchedMLPCritic(nn.Module):

    def __init__(self, n_obs, n_agents, hidden=256):
        super().__init__()
     self.n_agents = n_agents
        self.n_obs = n_obs
 # Determine the parameter count of the attention architecture.
        reference = AttentionCritic(n_obs, hidden=hidden)
        target = count_parameters(reference)
 # Flattening joint observations produces one feature vector.
        input_dim = n_obs * n_agents
  # Calculate the parameter count for a candidate MLP width.
        def parameter_count(width):
  first_layer = input_dim * width + width
            second_layer = width * width + width
            output_layer = width + 1
   return first_layer + second_layer + output_layer
# Build a centralized MLP with approximately equal capacity.
        self.network = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1)
        )
        self.target_parameters = target
        self.actual_parameters = count_parameters(self)
  # Estimate the team value without attention.
    def forward(self, observation):
      # This MLP expects a fixed number of robots.
        if observation.shape[-2:] != (
            self.n_agents,
            self.n_obs
        ):
  raise ValueError("Unexpected observation dimensions.")
 # Combine all robot observations into one input vector.
        x = observation.flatten(start_dim=-2)
# Calculate the shared team value.
        value = self.network(x)
  # Assign the same team value to every robot.
        return value.unsqueeze(-2).expand(
            *observation.shape[:-1], 1
        )
