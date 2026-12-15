import torch
from torch import nn
from transport.attention_critic import AttentionCritic


# Count the number of trainable parameters.
def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# Define a centralized critic without attention.
class MatchedMLPCritic(nn.Module):

    def __init__(self, n_obs, n_agents, hidden=256):
        super().__init__()

        self.n_agents = n_agents
        self.n_obs = n_obs

        # Determine the parameter count of the attention critic.
        reference = AttentionCritic(n_obs, hidden=hidden)
        target = count_parameters(reference)

        # Flatten joint observations into one feature vector.
        input_dim = n_obs * n_agents

        # Calculate the parameter count for a candidate MLP width.
        def parameter_count(width):
            first_layer = input_dim * width + width
            second_layer = width * width + width
            output_layer = width + 1

            return first_layer + second_layer + output_layer

        # Find the width that minimizes the parameter-count difference.
        width = min(
            range(1, target + 1),
            key=lambda w: abs(parameter_count(w) - target)
        )

        # Build a centralized MLP with approximately equal capacity.
        self.network = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1)
        )

        # Store parameter counts for experimental verification.
        self.target_parameters = target
        self.actual_parameters = count_parameters(self)

    def forward(self, observation):

        # This architecture requires a fixed team size.
        if observation.shape[-2:] != (
            self.n_agents,
            self.n_obs
        ):
            raise ValueError("Unexpected observation dimensions.")

        # Combine all robot observations into one vector.
        x = observation.flatten(start_dim=-2)

        # Estimate the shared team value.
        value = self.network(x)

        # Assign the same value to every robot.
        return value.unsqueeze(-2).expand(
            *observation.shape[:-1], 1
        )
