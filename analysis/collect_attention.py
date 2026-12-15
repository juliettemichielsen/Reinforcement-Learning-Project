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
# Run one scenario and record the critic's attention at every step.
@torch.no_grad()
def collect_trajectory(row, run_name, device="cpu"):

    cfg = load_config(run_name)

    # Reproduce the observation configuration used during training.
    extra = {}

    if getattr(cfg, "obs_faults", False):
        extra["obs_faults"] = True

    if getattr(cfg, "obs_door", False):
        extra["obs_door"] = True

    if getattr(cfg, "obs_corner", False):
        extra["obs_corner"] = True
 # Run one episode to obtain a complete individual trajectory.
    env = make_env(
        row,
        num_envs=1,
        device=device,
        torchrl=True,
        **extra
    )

    env = TransformedEnv(
        env,
        RewardSum(
            in_keys=[env.reward_key],
            out_keys=[("agents", "episode_reward")]
        )
    )
 cfg.n_agents = int(row["robots"])

    # Reconstruct the trained decentralized actor.
    policy = make_policy(
        env,
        cfg,
        torch.device(device)
    )

    policy_path = Path("runs") / run_name / "policy.pt"

    policy.load_state_dict(
        torch.load(
            policy_path,
            map_location=device,
            weights_only=True
        )
    )

    policy.eval()

    # Reset the simulator and read the initial observations.
    td = env.reset()

    observations = td["agents", "observation"]

    n_obs = observations.shape[-1]

    # Load the centralized critic separately from the actor.
    critic = load_critic(
        run_name,
        n_obs,
        device
    )
