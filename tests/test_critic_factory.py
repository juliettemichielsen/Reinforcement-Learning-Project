import torch
import pytest
from transport.critic_factory import make_experimental_critic
# Run the same interface test for every experimental critic.
@pytest.mark.parametrize(
    "critic_type",
    ["attention", "uniform", "matched_mlp"]
)
def test_critic_interface(critic_type):

    model = make_experimental_critic(
        critic_type=critic_type,
        n_obs=11,
        n_agents=4
    )
     observations = torch.randn(5, 4, 11)

    # Verify that all architectures have compatible outputs.
    assert model(observations).shape == (5, 4, 1)
    # Verify that invalid architecture names are rejected.
def test_invalid_critic():

    with pytest.raises(ValueError):

        make_experimental_critic(
            critic_type="invalid",
            n_obs=11,
            n_agents=4
        )
