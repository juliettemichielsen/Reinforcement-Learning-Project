"""Train MAPPO with different centralized critic architectures
on the dataset's train missions.

Based on the original experiments/database/train.py implementation.
The actor, PPO optimization and scenario sampling remain unchanged.

Supported critics:
    standard
    attention
    uniform
    matched_mlp

Only train rows are used during training.
Development, test and heldout scenarios remain unseen.
"""

import argparse
import csv
import json
import os
import random
import sys
import time

import torch
import numpy as np

# Import the wrapper that connects our critic to TorchRL.
from tensordict.nn import TensorDictModule

# Import the function that selects our experimental critic.
from transport.critic_factory import make_experimental_critic

from transport import train as base
from transport.database import MAX_STEPS, make_env, read_manifest

from transport.train import (
    ClipPPOLoss,
    LazyTensorStorage,
    ReplayBuffer,
    RewardSum,
    SamplerWithoutReplacement,
    SyncDataCollector,
    TransformedEnv,
    ValueEstimators
)


MANIFEST = os.path.join(
    "results", "database", "manifest.csv"
)

# Training seeds start far from the dataset's evaluation seeds.
SEED_OFFSET = 1000


def get_args():

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    p.add_argument(
        "--env",
        required=True,
        choices=["open", "doorway", "corner"]
    )

    p.add_argument(
        "--robots",
        type=int,
        required=True,
        help="team size (4 or 8 in the default dataset)"
    )

    p.add_argument("--run_name", required=True)
    p.add_argument("--manifest", default=MANIFEST)

    p.add_argument(
        "--n_iters",
        type=int,
        default=200,
        help="training rounds (one mission per round)"
    )

    p.add_argument(
        "--frames_per_round",
        type=int,
        default=10_000,
        help="about this many steps per round"
    )

    p.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    p.add_argument(
        "--entropy_coef",
        type=float,
        default=3e-3,
        help="entropy bonus. 0.003 (not transport/train.py's "
             "0.001): in a dev sweep (doorway and corner, "
             "4 robots, 2 seeds) it was the only value where "
             "every seed beat the starting policy; "
             "0.001 collapsed in one corner seed"
    )

    p.add_argument(
        "--target_kl",
        type=float,
        default=None,
        help="Stop updates within a round above 1.5 times "
             "this KL target. Disabled by default."
    )

    p.add_argument(
        "--fast",
        action="store_true",
        help="Use the vectorized CPU collector for plain "
             "doorway and corner training."
    )

    p.add_argument(
        "--init_actor",
        default=os.path.join("runs", "baseline", "policy.pt"),
        help="start from this actor ('none' = from scratch)"
    )

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")

    # Select the critic architecture used during training.
    # Keep standard MAPPO as the default baseline.
    p.add_argument(
        "--critic_type",
        choices=[
            "standard",
            "attention",
            "uniform",
            "matched_mlp"
        ],
        default="standard"
    )

    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint_every", type=int, default=4)
    args = p.parse_args()

    if args.fast and (
        args.env == "open"
        or args.device != "cpu"
        or args.robots not in (4, 8)
    ):
        p.error(
            "--fast supports CPU doorway and corner "
            "rows with 4 or 8 robots"
        )

    if args.target_kl is not None and not (
        0 < args.target_kl < float("inf")
    ):
        p.error("--target_kl must be positive and finite")

    if os.path.realpath(args.init_actor) == os.path.realpath(
        os.path.join("runs", args.run_name, "policy.pt")
    ):
        p.error("--run_name would overwrite the actor you start from")

    return args


def base_args(args):

    """The normal train.py settings (PPO numbers etc.),
    adjusted for this slice.
    """

    old = sys.argv

    sys.argv = ["train", "--p_fault", "0"]

    try:
        b = base.get_args()

    finally:
        sys.argv = old

    b.n_agents = args.robots
    b.target_kl = args.target_kl
    b.fast = args.fast
    b.lr = args.lr
    b.entropy_coef = args.entropy_coef
    b.seed = args.seed
    b.device = args.device
    b.run_name = args.run_name
    b.scenario = args.env
    b.obs_door = args.env == "doorway"
    b.obs_corner = args.env == "corner"
    b.max_steps = MAX_STEPS[args.env]

    b.num_envs = max(
        1,
        args.frames_per_round // b.max_steps
    )

    b.frames_per_batch = b.num_envs * b.max_steps
    b.n_iters = args.n_iters

    b.init_actor = (
        None
        if args.init_actor == "none"
        else args.init_actor
    )

    b.init_actor_pad = b.init_actor is not None

    return b


def build(row, b, round_seed, device):

    """A TorchRL env for one train row,
    with fresh starting positions.
    """

    fresh = dict(row, seed=round_seed)

    extra = (
        {"obs_door": True}
        if b.obs_door
        else {"obs_corner": True}
        if b.obs_corner
        else {}
    )

    env = make_env(
        fresh,
        num_envs=b.num_envs,
        device=device,
        torchrl=True,
        max_steps=b.max_steps,
        **extra
    )

    return TransformedEnv(
        env,
        RewardSum(
            in_keys=[env.reward_key],
            out_keys=[("agents", "episode_reward")]
        )
    )


def main():

    args = get_args()
    b = base_args(args)

    if b.frames_per_batch < b.minibatch_size:

        raise SystemExit(
            "Increase --frames_per_round to fit "
            "at least one PPO minibatch"
        )

    device = torch.device(args.device)

    if args.fast:

        from experiments.database.fast import collect

        torch.set_num_threads(1)

    torch.manual_seed(args.seed)

    rng = random.Random(args.seed)

    rows = read_manifest(
        args.manifest,
        split="train",
        env=args.env,
        robots=str(args.robots)
    )

    if not rows:

        raise SystemExit(
            f"No train rows for env={args.env}, "
            f"robots={args.robots} in {args.manifest}"
        )

    print(
        f"{len(rows)} train missions for {args.env} "
        f"with {args.robots} robots; "
        f"{b.num_envs} episodes x {b.max_steps} steps per round",
        flush=True
    )

    # Create a separate output directory for this experiment.
    out = os.path.join("runs", args.run_name)

    checkpoint = os.path.join(out, "training_state.pt")

    if args.resume:
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(checkpoint)
    else:
        os.makedirs(out, exist_ok=False)

    env = build(
        rows[0],
        b,
        SEED_OFFSET + args.seed * 100_000,
        device
    )

    # Keep the original decentralized actor for every experiment.
    policy = base.make_policy(env, b, device)

    # Use the original MAPPO critic for the baseline experiment.
    if args.critic_type == "standard":

        critic = base.make_critic(env, b, device)

    # Use one of our experimental critics for the other experiments.
    else:

        # Read the number of observation features per robot.
        n_obs = env.observation_spec[
            "agents", "observation"
        ].shape[-1]

        # Read the number of robots from the training configuration.
        n_agents = b.n_agents

        # Construct the selected critic using our critic factory.
        network = make_experimental_critic(
            critic_type=args.critic_type,
            n_obs=n_obs,
            n_agents=n_agents,
            hidden=256
        ).to(device)

        # Connect the critic to the existing TorchRL training pipeline.
        # The input is the joint observation of all robots.
        # The output is the estimated state value for each robot.
        critic = TensorDictModule(
            network,
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "state_value")]
        )

    # Count the trainable critic parameters.
    # We will use this information to compare architectural complexity.
    critic_parameters = sum(
        parameter.numel()
        for parameter in critic.parameters()
        if parameter.requires_grad
    )

    # Display the selected architecture and its parameter count.
    print(
        f"Critic: {args.critic_type} | "
        f"Parameters: {critic_parameters:,}",
        flush=True
    )

    if b.init_actor:

        base.load_actor(
            policy,
            b.init_actor,
            device,
            pad=True
        )

    env.close()

    # Save the original training settings together with our architecture.
    # This allows us to reproduce each experiment and load its checkpoints.
    cfg = dict(
        vars(b),
        dataset_manifest=args.manifest,
        dataset_env=args.env,
        trained_on="dataset train rows (experiments/database/train_attention.py)",
        critic_type=args.critic_type,
        critic_parameters=critic_parameters,
        critic_hidden=256
    )

    if args.resume:
        with open(os.path.join(out, "config.json")) as f:
            previous = json.load(f)
        for key in cfg:
            if key != "n_iters" and previous.get(key) != cfg[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")

    with open(os.path.join(out, "config.json"), "w") as f:

        json.dump(cfg, f, indent=2)

    loss_module = ClipPPOLoss(
        actor_network=policy,
        critic_network=critic,
        clip_epsilon=b.clip_epsilon,
        entropy_coeff=b.entropy_coef,
        normalize_advantage=False
    )

    reward_key = ("agents", "reward")

    loss_module.set_keys(
        reward=reward_key,
        action=("agents", "action"),
        value=("agents", "state_value"),
        done=("agents", "done"),
        terminated=("agents", "terminated")
    )

    loss_module.make_value_estimator(
        ValueEstimators.GAE,
        gamma=b.gamma,
        lmbda=b.lmbda
    )

    optim = torch.optim.Adam(
        loss_module.parameters(),
        b.lr
    )

    buffer = ReplayBuffer(
        storage=LazyTensorStorage(
            b.frames_per_batch,
            device=device
        ),
        sampler=SamplerWithoutReplacement(),
        batch_size=b.minibatch_size
    )

    start_iter = 0
    frames = 0
    elapsed = 0.0

    if args.resume:
        state = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        loss_module.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        start_iter = state["next_iter"]
        frames = state["frames"]
        elapsed = state["elapsed"]

        rng.setstate(state["mission_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])

        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])

        print(f"Resuming at iteration {start_iter}, frames {frames}")

        # Remove log entries newer than the last complete checkpoint.
        for filename in ("log.csv", "missions.csv"):
            path = os.path.join(out, filename)
            with open(path) as f:
                entries = list(csv.reader(f))
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(entries[0])
                writer.writerows(
                    r for r in entries[1:]
                    if int(r[0]) < start_iter
                )

    mode = "a" if args.resume else "w"
    log_f = open(os.path.join(out, "log.csv"), mode, newline="")
    mis_f = open(os.path.join(out, "missions.csv"), mode, newline="")
    log = csv.writer(log_f)
    mis = csv.writer(mis_f)

    if not args.resume:
        log.writerow([
            "iter", "frames", "mean_episode_reward",
            "success_rate", "frac_faulty", "seconds",
            "loss_actor", "loss_critic", "mission", "updates"
        ])
        mis.writerow([
            "iter", "id", "geometry", "faults", "noise", "round_seed"
        ])

    t0 = time.time() - elapsed

    for it in range(start_iter, b.n_iters):

        row = rng.choice(rows)

        round_seed = (
            SEED_OFFSET
            + args.seed * 100_000
            + it
            + 1
        )

        if args.fast:

            td = collect(
                dict(row, seed=round_seed),
                b.num_envs,
                policy
            )

        else:

            env = build(
                row,
                b,
                round_seed,
                device
            )

            collector = SyncDataCollector(
                env,
                policy,
                device=device,
                storing_device=device,
                frames_per_batch=b.frames_per_batch,
                total_frames=b.frames_per_batch
            )

            td = next(iter(collector))

            collector.shutdown()
            env.close()

        for k in ("done", "terminated"):

            td.set(
                ("next", "agents", k),
                td.get(("next", k))
                .unsqueeze(-1)
                .expand(
                    td.get_item_shape(("next",) + reward_key)
                )
            )

        rk = ("next",) + reward_key

        td.set(
            rk,
            td.get(rk) * b.reward_scale
        )

        with torch.no_grad():

            loss_module.value_estimator(
                td,
                params=loss_module.critic_network_params,
                target_params=loss_module.target_critic_network_params
            )

            # Broken robots' actions were overwritten,
            # so they give no policy-gradient signal.
            faulty = td.get(
                ("agents", "info", "faulty")
            ).bool()

            adv = td.get("advantage").masked_fill(
                faulty,
                0.0
            )

            healthy = ~faulty

            mu = adv[healthy].mean()
            sd = adv[healthy].std() + 1e-8

            td.set(
                "advantage",
                torch.where(
                    healthy,
                    (adv - mu) / sd,
                    torch.zeros_like(adv)
                )
            )

        buffer.empty()
        buffer.extend(td.reshape(-1))

        updates = 0
        stop = False

        for _ in range(b.num_epochs):

            for _ in range(
                b.frames_per_batch // b.minibatch_size
            ):

                sub = buffer.sample()

                l = loss_module(sub)

                if (
                    b.target_kl is not None
                    and l["kl_approx"].mean().item()
                    > 1.5 * b.target_kl
                ):

                    stop = True
                    break

                loss = (
                    l["loss_objective"]
                    + l["loss_critic"]
                    + l["loss_entropy"]
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    policy.parameters(),
                    1.0
                )

                torch.nn.utils.clip_grad_norm_(
                    critic.parameters(),
                    1.0
                )

                optim.step()
                optim.zero_grad()

                updates += 1

            if stop:
                break

        frames += td.numel()

        done = td.get(
            ("next", "done")
        ).squeeze(-1)

        ep_rew = td.get(
            ("next", "agents", "episode_reward")
        ).mean(-2).squeeze(-1)[done]

        success = td.get(
            ("next", "agents", "info", "success")
        )[..., 0, 0][done]

        mean_rew = (
            ep_rew.mean().item()
            if ep_rew.numel()
            else float("nan")
        )

        sr = (
            success.mean().item()
            if success.numel()
            else float("nan")
        )

        frac_faulty = faulty.float().mean().item()

        secs = time.time() - t0

        log.writerow([
            it,
            frames,
            mean_rew,
            sr,
            frac_faulty,
            round(secs, 1),
            l["loss_objective"].item(),
            l["loss_critic"].item(),
            row["id"],
            updates
        ])

        mis.writerow([
            it,
            row["id"],
            row["geometry"],
            row["faults"],
            row["noise"],
            round_seed
        ])

        log_f.flush()
        mis_f.flush()

        print(
            f"iter {it:4d} | "
            f"frames {frames:>9,} | "
            f"success {sr:5.2f} | "
            f"faulty {frac_faulty:.2f} | "
            f"critic {l['loss_critic'].item():7.3f} | "
            f"{secs / 60:5.1f} min | "
            f"{row['faults']}",
            flush=True
        )

        if (
            (it + 1) % args.checkpoint_every == 0
            or it + 1 == b.n_iters
        ):
            snapshot = os.path.join(
                out, "checkpoints", f"iter_{it+1:06d}"
            )
            os.makedirs(snapshot, exist_ok=True)

            torch.save(
                policy.state_dict(),
                os.path.join(snapshot, "policy.pt")
            )
            torch.save(
                critic.state_dict(),
                os.path.join(snapshot, "critic.pt")
            )

            with open(os.path.join(snapshot, "config.json"), "w") as f:
                json.dump(cfg, f, indent=2)

            state = {
                "model": loss_module.state_dict(),
                "optimizer": optim.state_dict(),
                "next_iter": it + 1,
                "frames": frames,
                "elapsed": time.time() - t0,
                "mission_rng": rng.getstate(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all()
                    if device.type == "cuda" else None
                ),
            }

            torch.save(state, checkpoint + ".tmp")
            os.replace(checkpoint + ".tmp", checkpoint)

            print(f"CHECKPOINT: {snapshot}", flush=True)

    # Save the final trained actor for mission evaluation.
    torch.save(
        policy.state_dict(),
        os.path.join(out, "policy.pt")
    )

    # Save the final trained critic for architectural analysis.
    torch.save(
        critic.state_dict(),
        os.path.join(out, "critic.pt")
    )

    # Close the training and mission log files.
    log_f.close()
    mis_f.close()

    print("saved to", out)


if __name__ == "__main__":
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.MATH):
        main()
