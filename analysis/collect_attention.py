from tensordict.nn import (
    InteractionType,
    set_interaction_type
)

from torchrl.envs import RewardSum, TransformedEnv

from transport.database import (
    make_env,
    read_manifest,
    MAX_STEPS
)

from transport.train import make_policy
from transport.attention_critic import AttentionCritic
from experiments.database.run import load_config
# Load the trained attention critic from its checkpoint.
def load_critic(run_name, n_obs, device):

    critic = AttentionCritic(n_obs=n_obs).to(device)

    path = Path("runs") / run_name / "critic.pt"

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )
# Extract the underlying network parameters if the critic
    # was saved inside a TensorDictModule.
    prefix = "module."

    if all(key.startswith(prefix) for key in checkpoint):

        checkpoint = {
            key[len(prefix):]: value
            for key, value in checkpoint.items()
        }

    # Require the saved parameters to match the architecture.
    critic.load_state_dict(checkpoint, strict=True)

    critic.eval()

    return critic
