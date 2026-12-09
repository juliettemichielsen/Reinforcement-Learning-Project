"""Check the corner scenario: draw example missions and test feasibility.

1. Draws example layouts (and their mirrors) to results/scenarios/corner_layouts.png.
2. Runs three controllers through corridors of several widths:
     - push_direct : hand-written pusher aiming straight at the goal (ignores the walls)
     - push_corner : hand-written pusher that drives the crate into the corner, then to the goal
     - <run>       : a trained team from runs/ (default: the open-floor baseline, which cannot see walls)
   and records how often the crate gets round the turn and reaches the goal.
   Writes results/scenarios/corner_<run>.csv (plus _<n><fault> with broken robots).

Usage (from the repository root):
    python -m experiments.scenarios.corner_check
    python -m experiments.scenarios.corner_check --episodes 30                          # quick
    python -m experiments.scenarios.corner_check --run corner_path --no_draw            # another trained team
    python -m experiments.scenarios.corner_check --n_faulty 1 --fault_mode frozen --no_draw
    python -m experiments.scenarios.corner_check --widths 0.7 --exit_widths 0.7 0.5 0.25   # narrow exits
"""
import argparse
import csv
import json
import os

import torch

from experiments.scenarios.doorway_check import push_towards
from transport.corner import make_corner_env, scenario_id

OUT = os.path.join("results", "scenarios")


def corner_aim(scn):
    """Drive the crate into the corner square, then along the exit leg to the goal."""
    pkg = scn.packages[0]
    c = scn.corner_centre
    # aim a little past the corner along the entry direction, so the crate ends up
    # fully inside the exit leg's column before the team switches to pushing along it
    past = torch.stack([scn.sx * 0.15, torch.zeros_like(scn.sy)], dim=-1)
    return torch.where(scn._before_turn().unsqueeze(-1), c + past, pkg.goal.state.pos)


def run_scripted(sid, episodes, steps, corner_aware, faults, n_agents=4):
    env = make_corner_env(sid, num_envs=episodes, max_steps=steps, torchrl=False,
                          n_agents=n_agents, **faults)
    env.reset()
    scn = env.scenario
    pkg = scn.packages[0]
    delivered = torch.zeros(episodes, dtype=torch.bool)
    turned = torch.zeros(episodes, dtype=torch.bool)
    for _ in range(steps):
        aim = corner_aim(scn) if corner_aware else pkg.goal.state.pos
        env.step([push_towards(a, pkg, aim) for a in env.agents])
        turned |= scn.crate_turned()
        delivered |= pkg.on_goal
    return turned.float().mean().item(), delivered.float().mean().item()


def load_run(run, sid, episodes, steps, faults):
    from torchrl.envs import RewardSum, TransformedEnv
    from transport.train import make_policy
    cfg = argparse.Namespace(**json.load(open(os.path.join("runs", run, "config.json"))))
    env = make_corner_env(sid, num_envs=episodes, max_steps=steps, n_agents=cfg.n_agents,
                          obs_faults=getattr(cfg, "obs_faults", False),
                          obs_corner=getattr(cfg, "obs_corner", False), **faults)
    env = TransformedEnv(env, RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]))
    policy = make_policy(env, cfg, torch.device("cpu"))
    policy.load_state_dict(torch.load(os.path.join("runs", run, "policy.pt"), map_location="cpu"))
    return env, policy


def run_policy(run, sid, episodes, steps, faults):
    from tensordict.nn import InteractionType, set_interaction_type
    env, policy = load_run(run, sid, episodes, steps, faults)
    scn = env.base_env._env.scenario
    turned = torch.zeros(episodes, dtype=torch.bool)
    delivered = torch.zeros(episodes, dtype=torch.bool)
    td = env.reset()
    with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
        for _ in range(steps):
            td = env.step(policy(td))
            turned |= scn.crate_turned()
            delivered |= scn.packages[0].on_goal
            td = td["next"]
    return turned.float().mean().item(), delivered.float().mean().item()


# ---------- pictures ----------
def draw_scene(ax, scn, agents, title, faulty=None):
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.transforms import Affine2D
    for wall in scn.walls:
        ax.add_patch(Circle(wall.state.pos[0].tolist(), wall.shape.radius, color="black"))
    pkg = scn.packages[0]
    ax.add_patch(Circle(pkg.goal.state.pos[0].tolist(), pkg.goal.shape.radius, color="#7fd17f"))
    L, W = scn.package_length, scn.package_width
    px, py = pkg.state.pos[0].tolist()
    crate = Rectangle((-L / 2, -W / 2), L, W, color="#d9534f")
    crate.set_transform(Affine2D().rotate(pkg.state.rot[0].item()).translate(px, py) + ax.transData)
    ax.add_patch(crate)
    for i, a in enumerate(agents):
        bad = faulty is not None and faulty[i]
        ax.add_patch(Circle(a.state.pos[0].tolist(), scn.agent_radius * 1.5,
                            color="#f0a020" if bad else "#1f5fbf"))
    lim = scn.y_hi
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7)


def draw_layouts(path, cases=((0.9, 0.9, 0.3), (0.6, 0.45, 0.3), (0.7, 0.7, 0.5)), seeds=(0, 1)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [(c, m) for c in cases for m in (0, 1, 2, 3)]
    fig, axes = plt.subplots(len(seeds), len(cols), figsize=(2.4 * len(cols), 2.5 * len(seeds)), squeeze=False)
    for r, s in enumerate(seeds):
        for c, ((w, e, l), m) in enumerate(cols):
            sid = scenario_id(w, e, l, mirror=m, seed=s)
            env = make_corner_env(sid, num_envs=1, torchrl=False)
            env.reset()
            draw_scene(axes[r][c], env.scenario, env.agents, sid)
    fig.suptitle("Corner missions: blue robots, red crate, green goal "
                 "(m0 = turn up, m1 = turn down, m2 = start right, m3 = both flips)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=float, nargs="+", default=[0.9, 0.7, 0.5],
                   help="entry corridor widths (crate is 0.3 wide)")
    p.add_argument("--exit_widths", type=float, nargs="+", default=None,
                   help="exit corridor widths (default: same as the entry width)")
    p.add_argument("--crate_length", type=float, default=0.3)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--steps", type=int, default=500, help="corner missions are longer than the doorway (300)")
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
        draw_layouts(os.path.join(OUT, "corner_layouts.png"))
    rows = []
    for w in args.widths:
        for e in (args.exit_widths or [w]):
            for mirror in args.mirrors:
                sid = scenario_id(w, e, args.crate_length, mirror=mirror, seed=args.seed)
                for name in ("push_direct", "push_corner", args.run):
                    if name == args.run:
                        turned, delivered = run_policy(args.run, sid, args.episodes, args.steps, faults)
                    else:
                        turned, delivered = run_scripted(sid, args.episodes, args.steps,
                                                         name == "push_corner", faults)
                    rows.append(dict(scenario=sid, width=w, exit_width=e, crate_length=args.crate_length,
                                     mirror=mirror, n_faulty=args.n_faulty,
                                     fault_mode=args.fault_mode if args.n_faulty else "none",
                                     controller=name, turned=round(turned, 3), delivered=round(delivered, 3)))
                    print(f"{sid:34s} {name:12s} turned {turned:5.2f}   delivered {delivered:5.2f}", flush=True)
    path = os.path.join(OUT, f"corner_{args.run}{tag}.csv")
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
