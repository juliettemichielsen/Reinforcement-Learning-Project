"""Test a team on rows of the scenario database and log every episode.

    python -m experiments.database.run --split test --limit 20                    # hand-written pusher, first 20 test rows
    python -m experiments.database.run --who baseline --split test --env open     # trained team from runs/baseline
    python -m experiments.database.run --who door_path --split test --env doorway --episodes 50
    python -m experiments.database.run --who baseline --ids open_r4_healthy_a0.00s0.00_s4 open_r4_frozen-closest-contact-perm_a0.00s0.00_s4
    python -m experiments.database.run --who baseline --split test --sample 100    # 100 random test rows (fixed choice)

--who push     hand-written pusher (open: straight at the goal; doorway: lines up with the door;
               corner: into the corner, then up the exit leg)
--who <run>    a trained team in runs/<run>/ (policy.pt + config.json). A team trained with
               --obs_door / --obs_corner sees the door or corner position: it runs on doorway and
               corner rows and skips open rows.

Writes (in results/database/<who>/ unless --out is given):
    episodes.csv  one line per episode: row id, columns, episode number, delivered, steps to delivery,
                  for each fault: did it start before the end (or before delivery), at which step,
                  which robot; and the environment measure (doorway: crate went through the door,
                  corner: crate got round the turn)
    summary.csv   one line per row: delivery rate, mean steps to delivery, how often each fault
                  started, the environment measure, and - if the healthy twin of the row (same
                  layout, seed and noise, no faults) was also run - its delivery rate and the cost
                  of the fault (healthy minus faulted)
"""
import argparse
import csv
import json
import hashlib
import math
import os
import random

import torch

from experiments.scenarios.corner_check import corner_aim
from experiments.scenarios.doorway_check import door_aim, push_towards
from transport.database import COLUMNS, MAX_STEPS, make_env, make_id, parse_faults, parse_geometry, \
    parse_noise, read_manifest

MANIFEST = os.path.join("results", "database", "manifest.csv")


def scripted_aim(scn, env):
    pkg = scn.packages[0]
    if env == "doorway":
        return door_aim(scn)
    if env == "corner":
        return corner_aim(scn)
    return pkg.goal.state.pos


def env_measure(scn, env):
    if env == "doorway":
        return scn.crate_through_door()
    if env == "corner":
        return scn.crate_turned()
    return None


def load_config(who):
    return argparse.Namespace(**json.load(open(os.path.join("runs", who, "config.json"))))


def run_row(row, who, episodes, device="cpu", cfg=None, package_mass=10.0, horizon=None):
    """Run one row; returns a list of per-episode dicts."""
    env_name = row["env"]
    steps = MAX_STEPS[env_name] if horizon is None else horizon
    n_faults = len(parse_faults(row["faults"]))
    if who == "push":
        env = make_env(row, num_envs=episodes, device=device, package_mass=package_mass, max_steps=steps)
        env.reset()
        scn = env.scenario

        def act():
            env.step([push_towards(a, scn.packages[0], scripted_aim(scn, env_name)) for a in env.agents])
    else:
        from tensordict.nn import InteractionType, set_interaction_type
        from torchrl.envs import RewardSum, TransformedEnv
        from transport.train import make_policy
        extra = {}
        if getattr(cfg, "obs_faults", False):
            extra["obs_faults"] = True
        if getattr(cfg, "obs_door", False) or getattr(cfg, "obs_corner", False):
            if env_name == "open":
                return None  # this team needs a door/corner position that the open floor doesn't have
            extra["obs_door" if env_name == "doorway" else "obs_corner"] = True
        env = make_env(row, num_envs=episodes, device=device, torchrl=True,
                       package_mass=package_mass, max_steps=steps, **extra)
        env = TransformedEnv(env, RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]))
        cfg = argparse.Namespace(**{**vars(cfg), "n_agents": int(row["robots"])})  # shared network: any team size
        policy = make_policy(env, cfg, torch.device(device))
        policy.load_state_dict(torch.load(os.path.join("runs", who, "policy.pt"), map_location=device, weights_only=True))
        policy.eval()
        scn = env.base_env._env.scenario
        state = {"td": env.reset()}

        def act():
            with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
                state["td"] = env.step(policy(state["td"]))["next"]

    pkg = scn.packages[0]
    if not math.isclose(float(pkg.mass), package_mass):
        raise ValueError("Requested crate mass was not applied")
    start_distance = (pkg.state.pos - pkg.goal.state.pos).norm(dim=-1).cpu()
    start_positions = torch.stack([entity.state.pos for entity in
                                  [*scn.world.agents, pkg, pkg.goal]], dim=1)
    start_hash = hashlib.sha256(start_positions.cpu().contiguous().numpy().tobytes()).hexdigest()
    delivered_at = torch.full((episodes,), -1, dtype=torch.long)
    trig = torch.full((episodes, max(n_faults, 1)), -1, dtype=torch.long)
    robot = torch.full((episodes, max(n_faults, 1)), -1, dtype=torch.long)
    measure = torch.zeros(episodes, dtype=torch.bool)
    for t in range(steps):
        act()
        running = delivered_at < 0
        # faults only count if they started before the crate was delivered
        trig[running] = scn.trigger_step[running].cpu()
        robot[running] = scn.fault_robot[running].cpu()
        m = env_measure(scn, env_name)
        if m is not None:
            measure |= m.cpu()
        newly = running & scn.packages[0].on_goal.cpu()
        delivered_at[newly] = t + 1
        if (delivered_at >= 0).all():
            break
    out = []
    for e in range(episodes):
        d = dict({k: row[k] for k in COLUMNS}, who=who, episode=e,
                 mass=package_mass, horizon=steps, start_hash=start_hash,
                 initial_distance=float(start_distance[e]),
                 delivered_by300=int(0 <= delivered_at[e] <= 300),
                 capped_time=int(delivered_at[e]) if delivered_at[e] >= 0 else steps,
                 delivered=int(delivered_at[e] >= 0),
                 steps_to_delivery=int(delivered_at[e]) if delivered_at[e] >= 0 else "")
        for k in range(n_faults):
            d[f"fault{k + 1}_started"] = int(trig[e, k] >= 0)
            d[f"fault{k + 1}_step"] = int(trig[e, k]) if trig[e, k] >= 0 else ""
            d[f"fault{k + 1}_robot"] = int(robot[e, k]) if robot[e, k] >= 0 else ""
        d["through_door" if env_name == "doorway" else "turned" if env_name == "corner" else "measure"] = \
            int(measure[e]) if env_name != "open" else ""
        out.append(d)
    env.close()
    return out


def mean(xs):
    xs = [x for x in xs if x != ""]
    return round(sum(xs) / len(xs), 3) if xs else ""


def summarise(rows_eps):
    summary = []
    for row, eps in rows_eps:
        s = dict({k: row[k] for k in COLUMNS}, who=eps[0]["who"], episodes=len(eps),
                 delivered=mean([e["delivered"] for e in eps]),
                 mean_steps_to_delivery=mean([e["steps_to_delivery"] for e in eps]),
                 mass=eps[0]["mass"], horizon=eps[0]["horizon"],
                 delivered_by300=mean([e["delivered_by300"] for e in eps]),
                 capped_time=mean([e["capped_time"] for e in eps]))
        for k in range(len(parse_faults(row["faults"]))):
            s[f"fault{k + 1}_started"] = mean([e[f"fault{k + 1}_started"] for e in eps])
            s[f"fault{k + 1}_mean_step"] = mean([e[f"fault{k + 1}_step"] for e in eps])
        key = "through_door" if row["env"] == "doorway" else "turned" if row["env"] == "corner" else None
        s["env_measure"] = mean([e[key] for e in eps]) if key else ""
        summary.append(s)
    # healthy twin: same layout, robots, noise and seed without faults
    by_id = {s["id"]: s for s in summary}
    for s in summary:
        twin = make_id(s["env"], parse_geometry(s["env"], s["geometry"]) if s["env"] != "open" else {},
                       s["robots"], [], parse_noise(s["noise"]), s["seed"])
        h = by_id.get(twin)
        s["healthy_delivered"] = h["delivered"] if h and twin != s["id"] else ""
        s["fault_cost"] = round(h["delivered"] - s["delivered"], 3) if h and twin != s["id"] else ""
        s["fault_cost_300"] = round(h["delivered_by300"] - s["delivered_by300"], 3) if h and twin != s["id"] else ""
        s["fault_delay"] = round(s["capped_time"] - h["capped_time"], 3) if h and twin != s["id"] else ""
    return summary


def write(path, dicts):
    keys = []
    for d in dicts:
        keys += [k for k in d if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(dicts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=MANIFEST)
    p.add_argument("--who", default="push", help="'push' or a run name in runs/")
    p.add_argument("--split", nargs="+", default=None, help="train dev test heldout (default: all but excluded)")
    p.add_argument("--env", nargs="+", default=None, help="open doorway corner")
    p.add_argument("--robots", nargs="+", default=None)
    p.add_argument("--ids", nargs="+", default=None, help="run exactly these row ids")
    p.add_argument("--sample", type=int, default=None, help="run this many randomly chosen rows (fixed choice)")
    p.add_argument("--limit", type=int, default=None, help="run only the first N rows")
    p.add_argument("--episodes", type=int, default=50, help="episodes per row")
    p.add_argument("--no_twins", action="store_true",
                   help="don't add the healthy twin of each faulted row (needed for fault_cost)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    p.add_argument("--package_mass", type=float, default=10.0,
                   help="override the database's default mass")
    p.add_argument("--horizon", type=int, default=None,
                   help="override the mission time limit (default: unchanged)")
    args = p.parse_args()
    if not math.isfinite(args.package_mass) or args.package_mass <= 0:
        p.error("--package_mass must be finite and positive")
    if args.episodes < 1 or (args.horizon is not None and args.horizon < 300):
        p.error("Use positive episodes and a horizon of at least 300")
    if (args.package_mass != 10 or args.horizon is not None) and args.out is None:
        p.error("Set --out for mass or horizon extensions to preserve standard benchmarks")

    rows = read_manifest(args.manifest, split=args.split, env=args.env, robots=args.robots, id=args.ids)
    if args.split is None and args.ids is None:
        rows = [r for r in rows if r["split"] != "excluded"]
    if args.sample:
        rows = random.Random(0).sample(rows, min(args.sample, len(rows)))
    if args.limit:
        rows = rows[: args.limit]
    if not args.no_twins:
        all_rows = {r["id"]: r for r in read_manifest(args.manifest)}
        have = {r["id"] for r in rows}
        for r in list(rows):
            twin = make_id(r["env"], parse_geometry(r["env"], r["geometry"]) if r["env"] != "open" else {},
                           r["robots"], [], parse_noise(r["noise"]), r["seed"])
            if twin not in have and twin in all_rows:
                rows.append(all_rows[twin])
                have.add(twin)
    cfg = None if args.who == "push" else load_config(args.who)
    digest = ""
    if cfg is not None:
        with open(os.path.join("runs", args.who, "policy.pt"), "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
    with open(args.manifest, "rb") as f:
        manifest_digest = hashlib.sha256(f.read()).hexdigest()
    out = args.out or os.path.join("results", "database", args.who)
    os.makedirs(out, exist_ok=True)

    rows_eps, all_eps = [], []
    for i, row in enumerate(rows):
        eps = run_row(row, args.who, args.episodes, args.device, cfg,
                      package_mass=args.package_mass, horizon=args.horizon)
        if eps is None:
            print(f"[{i + 1}/{len(rows)}] skip {row['id']} (this team needs a door or corner)")
            continue
        for e in eps:
            e["checkpoint_sha256"] = digest
            e["manifest_sha256"] = manifest_digest
        rows_eps.append((row, eps))
        all_eps += eps
        dl = sum(e["delivered"] for e in eps) / len(eps)
        print(f"[{i + 1}/{len(rows)}] {row['id']:90s} delivered {dl:.2f}", flush=True)
    if not rows_eps:
        print("nothing ran")
        return
    write(os.path.join(out, "episodes.csv"), all_eps)
    write(os.path.join(out, "summary.csv"), summarise(rows_eps))
    print("saved", os.path.join(out, "episodes.csv"), "and summary.csv")


if __name__ == "__main__":
    main()
