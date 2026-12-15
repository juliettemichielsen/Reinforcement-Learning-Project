"""Train dataset-based MAPPO with controlled fault curricula."""
import argparse
import csv
import json
import os
import sys
import time

import torch

from experiments.dataset_curriculum_v3.schedule import ARMS, mission_schedule

from transport import train as base  # same MAPPO pieces (and TorchRL imports) as transport/train.py
from transport.database import MAX_STEPS, make_env, read_manifest
from transport.train import (ClipPPOLoss, LazyTensorStorage, ReplayBuffer, RewardSum,
                             SamplerWithoutReplacement, SyncDataCollector, TransformedEnv, ValueEstimators)

MANIFEST = os.path.join("results", "database", "manifest.csv")
SEED_OFFSET = 1000  # training seeds start here, far from the dataset's seeds (0-5)


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, choices=["open", "doorway", "corner"])
    p.add_argument("--robots", type=int, required=True, help="team size (4 or 8 in the default dataset)")
    p.add_argument("--run_name", required=True)
    p.add_argument("--manifest", default=MANIFEST)
    p.add_argument("--n_iters", type=int, default=800, help="training rounds (one mission per round)")
    p.add_argument("--frames_per_round", type=int, default=10_000, help="about this many steps per round")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--entropy_coef", type=float, default=3e-3)
    p.add_argument("--init_actor", default=os.path.join("runs", "baseline", "policy.pt"),
                   help="start from this actor ('none' = from scratch)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--num_epochs", type=int, default=None)
    p.add_argument("--checkpoint_every", type=int, default=50)
    args = p.parse_args()
    if args.checkpoint_every <= 0:
        p.error("--checkpoint_every must be positive")
    if args.n_iters <= 0 or args.n_iters % 4:
        p.error("--n_iters must be positive and divisible by 4")
    if args.num_epochs is not None and args.num_epochs <= 0:
        p.error("--num_epochs must be positive")
    if os.path.realpath(args.init_actor) == os.path.realpath(os.path.join("runs", args.run_name, "policy.pt")):
        p.error("--run_name would overwrite the actor you start from")
    return args


def base_args(args):
    """The normal train.py settings (PPO numbers etc.), adjusted for this slice."""
    old = sys.argv
    sys.argv = ["train", "--p_fault", "0"]
    try:
        b = base.get_args()
    finally:
        sys.argv = old
    b.n_agents = args.robots
    b.lr = args.lr
    b.entropy_coef = args.entropy_coef
    b.seed = args.seed
    b.device = args.device
    b.run_name = args.run_name
    b.scenario = args.env
    b.obs_door = args.env == "doorway"
    b.obs_corner = args.env == "corner"
    b.max_steps = MAX_STEPS[args.env]
    b.num_envs = max(1, args.frames_per_round // b.max_steps)
    b.frames_per_batch = b.num_envs * b.max_steps
    b.n_iters = args.n_iters
    if args.num_epochs is not None:
        b.num_epochs = args.num_epochs
    b.init_actor = None if args.init_actor == "none" else args.init_actor
    b.init_actor_pad = b.init_actor is not None
    return b


def build(row, b, round_seed, device):
    """A TorchRL env for one train row, with fresh starting positions."""
    fresh = dict(row, seed=round_seed)
    extra = {"obs_door": True} if b.obs_door else {"obs_corner": True} if b.obs_corner else {}
    env = make_env(fresh, num_envs=b.num_envs, device=device, torchrl=True, max_steps=b.max_steps, **extra)
    return TransformedEnv(env, RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]))


def main():
    args = get_args()
    b = base_args(args)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    rows = read_manifest(args.manifest, split="train", env=args.env, robots=str(args.robots))
    if not rows:
        raise SystemExit(f"No train rows for env={args.env}, robots={args.robots} in {args.manifest}")
    print(f"{len(rows)} train missions for {args.env} with {args.robots} robots; "
          f"{b.num_envs} episodes x {b.max_steps} steps per round", flush=True)

    missions = mission_schedule(
        rows, args.arm, args.n_iters, args.seed
    )

    stage_size = args.n_iters // 4

    for stage in range(4):
        chunk = missions[stage * stage_size:(stage + 1) * stage_size]
        faulty_count = sum(r["faults"] != "healthy" for r in chunk)
        print(
            f"Stage {stage + 1}: {faulty_count}/{len(chunk)} "
            f"faulty missions ({faulty_count / len(chunk):.1%})",
            flush=True,
        )

    out = os.path.join("runs", args.run_name)
    os.makedirs(out, exist_ok=False)
    env = build(rows[0], b, SEED_OFFSET + args.seed * 100_000, device)
    policy = base.make_policy(env, b, device)
    critic = base.make_critic(env, b, device)
    if b.init_actor:
        base.load_actor(policy, b.init_actor, device, pad=True)
    env.close()
    torch.save(
        policy.state_dict(),
        os.path.join(out, "policy_round0000.pt")
    )
    cfg = dict(vars(b), dataset_manifest=args.manifest, dataset_env=args.env,
               trained_on="dataset curriculum V3 paired train rows",
               checkpoint_every=args.checkpoint_every,
               curriculum_arm=args.arm,
               curriculum_stages=4)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    loss_module = ClipPPOLoss(actor_network=policy, critic_network=critic, clip_epsilon=b.clip_epsilon,
                              entropy_coeff=b.entropy_coef, normalize_advantage=False)
    reward_key = ("agents", "reward")
    loss_module.set_keys(reward=reward_key, action=("agents", "action"), value=("agents", "state_value"),
                         done=("agents", "done"), terminated=("agents", "terminated"))
    loss_module.make_value_estimator(ValueEstimators.GAE, gamma=b.gamma, lmbda=b.lmbda)
    optim = torch.optim.Adam(loss_module.parameters(), b.lr)
    buffer = ReplayBuffer(storage=LazyTensorStorage(b.frames_per_batch, device=device),
                          sampler=SamplerWithoutReplacement(), batch_size=b.minibatch_size)

    log_f = open(os.path.join(out, "log.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["iter", "frames", "mean_episode_reward", "success_rate", "frac_faulty",
                  "seconds", "loss_actor", "loss_critic", "mission"])
    mis_f = open(os.path.join(out, "missions.csv"), "w", newline="")
    mis = csv.writer(mis_f)
    mis.writerow(["iter", "id", "geometry", "faults", "noise",
                  "round_seed", "stage", "faulty_mission"])
    t0, frames = time.time(), 0

    for it in range(b.n_iters):
        row = missions[it]
        round_seed = row["round_seed"]
        env = build(row, b, round_seed, device)
        collector = SyncDataCollector(env, policy, device=device, storing_device=device,
                                      frames_per_batch=b.frames_per_batch, total_frames=b.frames_per_batch)
        td = next(iter(collector))
        collector.shutdown()
        env.close()

        for k in ("done", "terminated"):
            td.set(("next", "agents", k),
                   td.get(("next", k)).unsqueeze(-1).expand(td.get_item_shape(("next",) + reward_key)))
        rk = ("next",) + reward_key
        td.set(rk, td.get(rk) * b.reward_scale)
        with torch.no_grad():
            loss_module.value_estimator(td, params=loss_module.critic_network_params,
                                        target_params=loss_module.target_critic_network_params)
            # broken robots' actions were overwritten, so they give no policy-gradient signal
            faulty = td.get(("agents", "info", "faulty")).bool()
            adv = td.get("advantage").masked_fill(faulty, 0.0)
            healthy = ~faulty
            mu, sd = adv[healthy].mean(), adv[healthy].std() + 1e-8
            td.set("advantage", torch.where(healthy, (adv - mu) / sd, torch.zeros_like(adv)))

        buffer.empty()
        buffer.extend(td.reshape(-1))
        for _ in range(b.num_epochs):
            for _ in range(b.frames_per_batch // b.minibatch_size):
                sub = buffer.sample()
                l = loss_module(sub)
                loss = l["loss_objective"] + l["loss_critic"] + l["loss_entropy"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                optim.step()
                optim.zero_grad()

        frames += td.numel()
        done = td.get(("next", "done")).squeeze(-1)
        ep_rew = td.get(("next", "agents", "episode_reward")).mean(-2).squeeze(-1)[done]
        success = td.get(("next", "agents", "info", "success"))[..., 0, 0][done]
        mean_rew = ep_rew.mean().item() if ep_rew.numel() else float("nan")
        sr = success.mean().item() if success.numel() else float("nan")
        frac_faulty = faulty.float().mean().item()
        secs = time.time() - t0
        log.writerow([it, frames, mean_rew, sr, frac_faulty, round(secs, 1),
                      l["loss_objective"].item(), l["loss_critic"].item(), row["id"]])
        mis.writerow([it, row["id"], row["geometry"], row["faults"],
                      row["noise"], round_seed, it // stage_size + 1,
                      int(row["faults"] != "healthy")])
        log_f.flush(); mis_f.flush()
        print(f"iter {it:4d} | frames {frames:>9,} | success {sr:5.2f} | faulty {frac_faulty:.2f} | "
              f"critic {l['loss_critic'].item():7.3f} | {secs / 60:5.1f} min | {row['faults']}", flush=True)
        if (it + 1) % stage_size == 0:
            stage = (it + 1) // stage_size
            torch.save(
                policy.state_dict(),
                os.path.join(out, f"policy_stage{stage}.pt")
            )

        if (it + 1) % args.checkpoint_every == 0:
            torch.save(
                policy.state_dict(),
                os.path.join(out, f"policy_round{it + 1:04d}.pt")
            )

        if it % 10 == 0:
            torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))

    torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))
    print("saved to", out)


if __name__ == "__main__":
    main()
