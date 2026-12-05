"""Check the doorway scenario: draw example missions and test feasibility.

1. Draws example layouts (and their mirrors) to results/scenarios/doorway_layouts.png.
2. With nobody broken, runs three controllers through doors of several widths:
     - push_direct : hand-written pusher aiming straight at the goal (ignores the wall)
     - push_door   : hand-written pusher that steers the crate to the door first
     - baseline    : the trained open-floor team (runs/baseline), which cannot see walls
   and records how often the crate gets through the door and reaches the goal.
   Writes results/scenarios/doorway_feasibility.csv.

Usage (from the repository root):
    python -m experiments.scenarios.doorway_check
    python -m experiments.scenarios.doorway_check --episodes 50 --widths 0.9 0.6   # quick
    python -m experiments.scenarios.doorway_check --n_faulty 1 --fault_mode adversarial   # one wrong-way robot
"""
import argparse
import csv
import json
import os

import torch

from transport.doorway import make_doorway_env, scenario_id

OUT = os.path.join("results", "scenarios")


# ---------- hand-written controllers ----------
def push_towards(agent, pkg, aim):
    """Go behind the crate (relative to `aim`) and push it towards `aim`."""
    dg = aim - pkg.state.pos
    dg = dg / (dg.norm(dim=-1, keepdim=True) + 1e-6)
    rel = agent.state.pos - pkg.state.pos
    behind = (rel * dg).sum(-1, keepdim=True) < -0.12
    perp = torch.stack([-dg[:, 1], dg[:, 0]], -1)
    side = torch.sign((rel * perp).sum(-1, keepdim=True) + 1e-6)
    around = pkg.state.pos + perp * side * 0.3 - dg * 0.25
    push = pkg.state.pos - dg * 0.15
    tgt = torch.where(behind, push, around)
    v = tgt - agent.state.pos
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
    v = torch.where(behind, v + dg * 0.7, v)
    return v / (v.norm(dim=-1, keepdim=True) + 1e-6)


def door_aim(scn):
    """Where the crate should go next: line up with the door, go through it, then to the goal."""
    pkg = scn.packages[0]
    dc = scn.door_centre                    # (n, 2)
    wx, dy = dc[:, :1], dc[:, 1:]
    p = pkg.state.pos
    sx = scn.sx.unsqueeze(-1)               # +1: start on the left, -1: start on the right
    line_up = torch.cat([wx - sx * 0.35, dy], -1)
    through = torch.cat([wx + sx * 0.45, dy], -1)
    slack = scn.door_width / 2 - max(scn.package_length, scn.package_width) / 2
    ahead = (p[:, :1] - wx) * sx            # < 0 while still on the start side
    start_side = ahead < 0
    aligned = (p[:, 1:] - dy).abs() < max(slack, 0.02)
    near_wall = ahead > -0.4
    aim = torch.where(aligned | near_wall, through, line_up)
    return torch.where(start_side, aim, pkg.goal.state.pos)


def run_scripted(sid, episodes, steps, door_aware, faults):
    env = make_doorway_env(sid, num_envs=episodes, max_steps=steps, torchrl=False, **faults)
    env.reset()
    scn = env.scenario
    pkg = scn.packages[0]
    delivered = torch.zeros(episodes, dtype=torch.bool)
    crossed = torch.zeros(episodes, dtype=torch.bool)
    for _ in range(steps):
        aim = door_aim(scn) if door_aware else pkg.goal.state.pos
        env.step([push_towards(a, pkg, aim) for a in env.agents])
        crossed |= scn.crate_through_door()
        delivered |= pkg.on_goal
    return crossed.float().mean().item(), delivered.float().mean().item()


def run_policy(run, sid, episodes, steps, faults):
    from tensordict.nn import InteractionType, set_interaction_type
    from torchrl.envs import RewardSum, TransformedEnv
    from transport.train import make_policy
    cfg = argparse.Namespace(**json.load(open(os.path.join("runs", run, "config.json"))))
    env = make_doorway_env(sid, num_envs=episodes, max_steps=steps, n_agents=cfg.n_agents,
                           obs_faults=getattr(cfg, "obs_faults", False),
                           obs_door=getattr(cfg, "obs_door", False), **faults)
    env = TransformedEnv(env, RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]))
    policy = make_policy(env, cfg, torch.device("cpu"))
    policy.load_state_dict(torch.load(os.path.join("runs", run, "policy.pt"), map_location="cpu"))
    scn = env.base_env._env.scenario
    crossed = torch.zeros(episodes, dtype=torch.bool)
    delivered = torch.zeros(episodes, dtype=torch.bool)
    td = env.reset()
    with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
        for _ in range(steps):
            td = env.step(policy(td))
            crossed |= scn.crate_through_door()
            delivered |= scn.packages[0].on_goal
            td = td["next"]
    return crossed.float().mean().item(), delivered.float().mean().item()


# ---------- pictures ----------
def draw_layouts(path, widths=(0.9, 0.45), seeds=(0, 1)):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    cols = [(w, m) for w in widths for m in (0, 1, 2, 3)]
    fig, axes = plt.subplots(len(seeds), len(cols), figsize=(2.6 * len(cols), 2.6 * len(seeds)), squeeze=False)
    for r, s in enumerate(seeds):
        for c, (w, m) in enumerate(cols):
            sid = scenario_id(w, door_y=0.3, mirror=m, seed=s)
            env = make_doorway_env(sid, num_envs=1, torchrl=False)
            env.reset()
            scn = env.scenario
            ax = axes[r][c]
            for wall in scn.walls:
                ax.add_patch(Circle(wall.state.pos[0].tolist(), wall.shape.radius, color="black"))
            pkg = scn.packages[0]
            g = pkg.goal.state.pos[0].tolist()
            ax.add_patch(Circle(g, pkg.goal.shape.radius, color="#7fd17f"))
            px, py = pkg.state.pos[0].tolist()
            ax.add_patch(Rectangle((px - scn.package_length / 2, py - scn.package_width / 2),
                                   scn.package_length, scn.package_width, color="#d9534f"))
            for a in env.agents:
                ax.add_patch(Circle(a.state.pos[0].tolist(), scn.agent_radius * 1.5, color="#1f5fbf"))
            lim = scn.y_hi
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(sid, fontsize=7)
    fig.suptitle("Doorway missions: blue robots, red crate, green goal (m0 = original, m1 = top/bottom flip, m2 = left/right flip, m3 = both)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=float, nargs="+", default=[0.9, 0.6, 0.45, 0.35, 0.25])
    p.add_argument("--door_y", type=float, default=0.3)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mirrors", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--run", default="baseline")
    p.add_argument("--n_faulty", type=int, default=0, help="number of broken robots (0 = healthy)")
    p.add_argument("--fault_mode", default="adversarial", choices=["frozen", "random", "adversarial"])
    p.add_argument("--no_draw", action="store_true", help="skip the layout picture")
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)

    faults = dict(n_faulty=args.n_faulty, fault_mode=args.fault_mode) if args.n_faulty else {}
    tag = f"_{args.n_faulty}{args.fault_mode}" if args.n_faulty else ""
    if not args.no_draw:
        draw_layouts(os.path.join(OUT, "doorway_layouts.png"))
    rows = []
    for w in args.widths:
        for mirror in args.mirrors:
            sid = scenario_id(w, door_y=args.door_y, mirror=mirror, seed=args.seed)
            for name in ("push_direct", "push_door", args.run):
                if name == args.run:
                    crossed, delivered = run_policy(args.run, sid, args.episodes, args.steps, faults)
                else:
                    crossed, delivered = run_scripted(sid, args.episodes, args.steps, name == "push_door", faults)
                rows.append(dict(scenario=sid, door_width=w, mirror=mirror, n_faulty=args.n_faulty,
                                 fault_mode=args.fault_mode if args.n_faulty else "none", controller=name,
                                 through_door=round(crossed, 3), delivered=round(delivered, 3)))
                print(f"{sid:28s} {name:12s} through door {crossed:5.2f}   delivered {delivered:5.2f}", flush=True)
    path = os.path.join(OUT, f"doorway_feasibility{tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
