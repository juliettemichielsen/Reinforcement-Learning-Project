import argparse
from pathlib import Path

import numpy as np
import torch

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

    # Extract the network parameters if the critic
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


# Run one scenario and record attention at every timestep.
@torch.no_grad()
def collect_trajectory(row, run_name, device="cpu"):

    cfg = load_config(run_name)

    if getattr(cfg, "critic_type", None) != "attention":
        raise ValueError("Expected a trained attention critic.")

    # Reproduce the observation configuration used during training.
    extra = {}

    if getattr(cfg, "obs_faults", False):
        extra["obs_faults"] = True

    if getattr(cfg, "obs_door", False):
        extra["obs_door"] = True

    if getattr(cfg, "obs_corner", False):
        extra["obs_corner"] = True

    # Run one episode to obtain an individual trajectory.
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

    attention_history = []
    trigger_history = []
    robot_history = []
    faulty_history = []

    delivered = False

    try:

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

        # Reset the simulator and read initial observations.
        td = env.reset()

        observations = td["agents", "observation"]
        n_obs = observations.shape[-1]

        # Load the centralized critic separately.
        critic = load_critic(
            run_name,
            n_obs,
            device
        )

        scenario = env.base_env._env.scenario

        for step in range(MAX_STEPS[row["env"]]):

            # Read the current joint observations.
            observations = td["agents", "observation"]

            # Extract one attention matrix per attention head.
            weights = critic.get_attention_weights(
                observations
            )

            attention_history.append(
                weights.squeeze(0).cpu().numpy()
            )

            # Record when each fault was triggered.
            trigger_history.append(
                scenario.trigger_step[0].cpu().numpy().copy()
            )

            # Record which robot was affected.
            robot_history.append(
                scenario.fault_robot[0].cpu().numpy().copy()
            )

            # Record which robots are currently faulty.
            # This distinguishes active and recovered faults.
            faulty_history.append(
                scenario.faulty[0].cpu().numpy().copy()
            )

            # Select actions using the trained actor.
            with set_interaction_type(
                InteractionType.DETERMINISTIC
            ):

                td = env.step(policy(td))["next"]

            # Stop once the crate reaches its destination.
            delivered = bool(
                scenario.packages[0].on_goal[0].item()
            )

            if delivered:
                break

    finally:

        env.close()

    return {
        "attention": np.asarray(attention_history),
        "trigger_steps": np.asarray(trigger_history),
        "fault_robots": np.asarray(robot_history),
        "active_faults": np.asarray(faulty_history),
        "delivered": delivered,
        "scenario_id": row["id"]
    }


# Select a database scenario and save its trajectory.
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--run", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--device", default="cpu")

    parser.add_argument(
        "--manifest",
        default="results/database/manifest.csv"
    )

    parser.add_argument(
        "--out",
        default="results/attention_analysis/trajectory.npz"
    )

    args = parser.parse_args()

    # Retrieve the exact requested scenario.
    rows = read_manifest(
        args.manifest,
        id=[args.id]
    )

    if len(rows) != 1:
        raise ValueError("Expected exactly one scenario.")

    trajectory = collect_trajectory(
        rows[0],
        args.run,
        args.device
    )

    # Save attention matrices and fault information together.
    output = Path(args.out)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(output, **trajectory)

    print("Scenario:", trajectory["scenario_id"])
    print("Delivered:", trajectory["delivered"])
    print("Attention shape:", trajectory["attention"].shape)
    print("Saved:", output)


if __name__ == "__main__":
    main()
