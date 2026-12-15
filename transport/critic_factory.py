from transport.attention_critic import AttentionCritic
from transport.uniform_attention_critic import UniformAttentionCritic
from transport.matched_mlp_critic import MatchedMLPCritic

# Construct the requested experimental critic.
def make_experimental_critic(
    critic_type,
    n_obs,
    n_agents,
    hidden=256
):

# Select the learned multi-head attention architecture.
    if critic_type == "attention":
        return AttentionCritic(
            n_obs=n_obs,
            hidden=hidden
        )
 # Select the uniform-attention control.
    if critic_type == "uniform":
        return UniformAttentionCritic(
            n_obs=n_obs,
            hidden=hidden
        )
 # Select the parameter-matched MLP control.
    if critic_type == "matched_mlp":
        return MatchedMLPCritic(
            n_obs=n_obs,
            n_agents=n_agents,
            hidden=hidden
        )
    # Reject unsupported architecture names.
    raise ValueError(f"Unknown critic type: {critic_type}")
