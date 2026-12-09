"""Train plain MAPPO on the dataset's train missions.

One model per environment and team size (MAPPO's critic is built for a fixed team size, and
doorway/corner robots see 2 extra inputs). Every training round builds a new mission from a
random **train** row of that slice: its layout, mirror, faults (which robot, type, moment,
duration) and noise. Each round holds complete episodes (20 episodes x 500 steps in the corner,
33 x 300 elsewhere), so faults that happen late in a mission are trained on too.

Starting positions are fresh every round (the row's seed is not reused), so training never
meets the test missions' exact starts. Only `train` rows are used: dev, test, heldout and
excluded rows never are, so the held-out combinations stay unseen.

    python -m experiments.database.train --env corner --robots 4 --run_name db_corner_r4
    python -m experiments.database.train --env doorway --robots 8 --run_name db_doorway_r8
    python -m experiments.database.train --env open --robots 4 --run_name db_open_r4 --n_iters 100

    # then test it on the test missions:
    python -m experiments.database.run --who db_corner_r4 --split test --env corner --robots 4

Saves runs/<run_name>/policy.pt, config.json (readable by run.py), log.csv (one line per round)
and missions.csv (which train row each round used).
"""
import argparse
import csv
import json
import hashlib
import math
import os
import random
import sys
import time

import torch

from transport import train as base  # same MAPPO pieces (and TorchRL imports) as transport/train.py
from transport.database import MAX_STEPS, make_env, parse_faults, read_manifest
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
    p.add_argument("--n_iters", type=int, default=200, help="training rounds (one mission per round)")
    p.add_argument("--frames_per_round", type=int, default=10_000, help="about this many steps per round")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--init_actor", default=os.path.join("runs", "baseline", "policy.pt"),
                   help="start from this actor ('none' = from scratch)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--masses", type=float, nargs="+", default=[10.0],
                   help="crate masses; one per round, balanced shuffled blocks")
    p.add_argument("--exclude_partial", action="store_true",
                   help="omit train missions containing partial actuator faults (both arms must match)")
    args = p.parse_args()
    if os.path.realpath(args.init_actor) == os.path.realpath(os.path.join("runs", args.run_name, "policy.pt")):
        p.error("--run_name would overwrite the actor you start from")
    if args.n_iters < 1 or args.frames_per_round < MAX_STEPS[args.env]:
        p.error("Use positive training rounds and at least one full episode per round")
    if any(not math.isfinite(m) or m <= 0 for m in args.masses) or len(set(args.masses)) != len(args.masses):
        p.error("--masses must be finite, positive and distinct")
    if len(args.masses) > 1 and args.n_iters % len(args.masses):
        p.error("Use a number of rounds divisible by the number of masses")
    if os.path.exists(os.path.join("runs", args.run_name)):
        p.error("Run directory already exists; choose another --run_name to protect saved weights")
    return args


def mass_schedule(masses, rounds, seed):
    """Independent RNG keeps the mission draw sequence identical between arms."""
    rng = random.Random(seed + 10_000_000)
    for _ in range(0, rounds, len(masses)):
        block = list(masses)
        rng.shuffle(block)
        yield from block


def base_args(args):
    """The normal train.py settings (PPO numbers etc.), adjusted for this slice."""
    old = sys.argv
    sys.argv = ["train", "--p_fault", "0"]
    try:
        b = base.get_args()
    finally:
        sys.argv = old
    b.n_agents = args.robots
    b.package_mass = args.masses[0]
    b.lr = args.lr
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
    b.init_actor = None if args.init_actor == "none" else args.init_actor
    b.init_actor_pad = b.init_actor is not None
    return b


def build(row, b, round_seed, device, mass=None):
    """A TorchRL env for one train row, with fresh starting positions."""
    fresh = dict(row, seed=round_seed)
    extra = {"obs_door": True} if b.obs_door else {"obs_corner": True} if b.obs_corner else {}
    mass = b.package_mass if mass is None else mass
    env = make_env(fresh, num_envs=b.num_envs, device=device, torchrl=True,
                   max_steps=b.max_steps, package_mass=mass, **extra)
    if not math.isclose(float(env._env.scenario.packages[0].mass), mass):
        env.close()
        raise ValueError("Requested crate mass was not applied")
    return TransformedEnv(env, RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]))


def main():
    args = get_args()
    b = base_args(args)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    rows = read_manifest(args.manifest, split="train", env=args.env, robots=str(args.robots))
    if args.exclude_partial:
        rows = [row for row in rows if not any(f["type"] == "partial" for f in parse_faults(row["faults"]))]
    if not rows:
        raise SystemExit(f"No train rows for env={args.env}, robots={args.robots} in {args.manifest}")
    masses = list(mass_schedule(args.masses, b.n_iters, args.seed))
    print(f"{len(rows)} train missions for {args.env} with {args.robots} robots; "
          f"{b.num_envs} episodes x {b.max_steps} steps per round", flush=True)

    out = os.path.join("runs", args.run_name)
    os.makedirs(out, exist_ok=True)
    env = build(rows[0], b, SEED_OFFSET + args.seed * 100_000, device)
    policy = base.make_policy(env, b, device)
    critic = base.make_critic(env, b, device)
    if b.init_actor:
        base.load_actor(policy, b.init_actor, device, pad=True)
    env.close()
    with open(args.manifest, "rb") as f:
        manifest_sha = hashlib.sha256(f.read()).hexdigest()
    init_sha = None
    if b.init_actor:
        with open(b.init_actor, "rb") as f:
            init_sha = hashlib.sha256(f.read()).hexdigest()
    cfg = dict(vars(b), dataset_manifest=args.manifest, dataset_env=args.env,
               trained_on="dataset train rows (experiments/database/train.py)",
               dataset_manifest_sha256=manifest_sha, init_actor_sha256=init_sha,
               training_masses=args.masses, exclude_partial=args.exclude_partial,
               training_mass_schedule="balanced_shuffled_blocks")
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
    mis.writerow(["iter", "id", "geometry", "faults", "noise", "round_seed", "mass"])
    t0, frames = time.time(), 0

    for it in range(b.n_iters):
        row = rng.choice(rows)
        round_seed = SEED_OFFSET + args.seed * 100_000 + it + 1
        mass = masses[it]
        env = build(row, b, round_seed, device, mass)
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
        mis.writerow([it, row["id"], row["geometry"], row["faults"], row["noise"], round_seed, mass])
        log_f.flush(); mis_f.flush()
        print(f"iter {it:4d} | frames {frames:>9,} | success {sr:5.2f} | faulty {frac_faulty:.2f} | "
              f"critic {l['loss_critic'].item():7.3f} | {secs / 60:5.1f} min | mass {mass:g} | {row['faults']}", flush=True)
        if it % 10 == 0:
            torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))

    torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))
    log_f.close()
    mis_f.close()
    if frames != b.n_iters * b.frames_per_batch:
        raise ValueError("Unexpected total training frames")
    with open(os.path.join(out, "completed.json"), "w") as f:
        json.dump({"rounds": b.n_iters, "frames": frames}, f, indent=2)
    print("saved to", out)


if __name__ == "__main__":
    main()
