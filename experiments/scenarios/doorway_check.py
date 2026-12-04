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
    wx, dy = scn.door_centre
    p = pkg.state.pos
    n = p.shape[0]
    sx = scn.sx  # +1: start on the left, -1: start on the right
    line_up = torch.tensor([wx - sx * 0.35, dy]).expand(n, 2)
    through = torch.tensor([wx + sx * 0.45, dy]).expand(n, 2)
    slack = scn.door_width / 2 - max(scn.package_length, scn.package_width) / 2
    ahead = (p[:, :1] - wx) * sx          # < 0 while still on the start side
    start_side = ahead < 0
    aligned = (p[:, 1:] - dy).abs() < max(slack, 0.02)
    near_wall = ahead > -0.4
    aim = torch.where(aligned | near_wall, through, line_up)
    return torch.where(start_side, aim, pkg.goal.state.pos)


def run_scripted(sid, episodes, steps, door_aware):
    env = make_doorway_env(sid, num_envs=episodes, max_steps=steps, torchrl=False)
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


def run_policy(run, sid, episodes, steps):
    from tensordict.nn import InteractionType, set_interaction_type
    from torchrl.envs import RewardSum, TransformedEnv
    from transport.train import make_policy
    cfg = argparse.Namespace(**json.load(open(os.path.join("runs", run, "config.json"))))
    env = make_doorway_env(sid, num_envs=episodes, max_steps=steps, n_agents=cfg.n_agents)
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
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)

    draw_layouts(os.path.join(OUT, "doorway_layouts.png"))
    rows = []
    for w in args.widths:
        for mirror in args.mirrors:
            sid = scenario_id(w, door_y=args.door_y, mirror=mirror, seed=args.seed)
            for name in ("push_direct", "push_door", args.run):
                if name == args.run:
                    crossed, delivered = run_policy(args.run, sid, args.episodes, args.steps)
                else:
                    crossed, delivered = run_scripted(sid, args.episodes, args.steps, name == "push_door")
                rows.append(dict(scenario=sid, door_width=w, mirror=mirror, controller=name,
                                 through_door=round(crossed, 3), delivered=round(delivered, 3)))
                print(f"{sid:28s} {name:12s} through door {crossed:5.2f}   delivered {delivered:5.2f}", flush=True)
    path = os.path.join(OUT, "doorway_feasibility.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", path, "and", os.path.join(OUT, "doorway_layouts.png"))


if __name__ == "__main__":
    main()
