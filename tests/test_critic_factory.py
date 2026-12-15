import pytest
import torch

from transport.critic_factory import make_experimental_critic
from transport.attention_critic import AttentionCritic
from transport.uniform_attention_critic import UniformAttentionCritic
from transport.matched_mlp_critic import MatchedMLPCritic


# Verify that each critic type creates the correct architecture.
@pytest.mark.parametrize(
    "critic_type, expected_class",
    [
        ("attention", AttentionCritic),
        ("uniform", UniformAttentionCritic),
        ("matched_mlp", MatchedMLPCritic),
    ]
)
def test_critic_factory(critic_type, expected_class):

    critic = make_experimental_critic(
        critic_type=critic_type,
        n_obs=11,
        n_agents=4,
        hidden=256
    )

    # Verify the instantiated architecture.
    assert type(critic) is expected_class

    # Generate a batch of joint robot observations.
    observations = torch.randn(5, 4, 11)

    # Verify the critic output dimensions.
    values = critic(observations)

    assert values.shape == (5, 4, 1)

    # Verify numerical stability.
    assert torch.isfinite(values).all()


# Verify that unsupported critic types raise an error.
def test_invalid_critic_type():

    with pytest.raises(ValueError):

        make_experimental_critic(
            critic_type="invalid",
            n_obs=11,
            n_agents=4,
            hidden=256
        )
