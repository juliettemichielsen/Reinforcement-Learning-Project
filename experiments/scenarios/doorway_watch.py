"""Watch one doorway episode as an animation.

    python -m experiments.scenarios.doorway_watch                          # trained baseline, opens a window
    python -m experiments.scenarios.doorway_watch --who push               # hand-written pusher
    python -m experiments.scenarios.doorway_watch --id door_w0.45_y0.30_m1_s2
    python -m experiments.scenarios.doorway_watch --save doorway.gif       # save instead of showing
    python -m experiments.scenarios.doorway_watch --n_faulty 1 --fault_mode adversarial   # one wrong-way robot

Blue = robots, orange = broken robot, red = crate (turns green on the goal), green circle = goal, black = wall.
"""
import argparse
import json
import os

import torch

from transport.doorway import make_doorway_env
from experiments.scenarios.doorway_check import door_aim, push_towards


def record(sid, who, steps, faults):
    """Run one episode and return a list of frames (positions per step)."""
    if who == "push":
        env = make_doorway_env(sid, num_envs=1, max_steps=steps, torchrl=False, **faults)
        env.reset()
        scn = env.scenario
        agents = env.agents
        def step():
            env.step([push_towards(a, scn.packages[0], door_aim(scn)) for a in agents])
    else:
        from tensordict.nn import InteractionType, set_interaction_type
        from torchrl.envs import RewardSum, TransformedEnv
        from transport.train import make_policy
        cfg = argparse.Namespace(**json.load(open(os.path.join("runs", who, "config.json"))))
        env = make_doorway_env(sid, num_envs=1, max_steps=steps, n_agents=cfg.n_agents,
                               obs_faults=getattr(cfg, "obs_faults", False),
                               obs_door=getattr(cfg, "obs_door", False), **faults)
        env = TransformedEnv(env, RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]))
        policy = make_policy(env, cfg, torch.device("cpu"))
        policy.load_state_dict(torch.load(os.path.join("runs", who, "policy.pt"), map_location="cpu"))
        scn = env.base_env._env.scenario
        agents = scn.world.agents
        state = {"td": env.reset()}
        def step():
            with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
                state["td"] = env.step(policy(state["td"]))["next"]

    pkg = scn.packages[0]
    frames = []
    for t in range(steps):
        frames.append(dict(robots=[a.state.pos[0].tolist() for a in agents],
                           crate=pkg.state.pos[0].tolist(), on_goal=bool(pkg.on_goal[0])))
        if pkg.on_goal[0]:
            break
        step()
    return scn, frames, scn.faulty[0].tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", default="door_w0.60_y0.30_m0_s0", help="scenario ID")
    p.add_argument("--who", default="baseline", help="'push' or a run name in runs/")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--save", default=None, help="e.g. doorway.gif")
    p.add_argument("--n_faulty", type=int, default=0, help="number of broken robots")
    p.add_argument("--fault_mode", default="adversarial", choices=["frozen", "random", "adversarial"])
    args = p.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle, Rectangle

    faults = dict(n_faulty=args.n_faulty, fault_mode=args.fault_mode) if args.n_faulty else {}
    scn, frames, broken = record(args.id, args.who, args.steps, faults)
    fig, ax = plt.subplots(figsize=(5, 5))
    lim = scn.y_hi
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for w in scn.walls:
        ax.add_patch(Circle(w.state.pos[0].tolist(), w.shape.radius, color="black"))
    goal = scn.packages[0].goal
    ax.add_patch(Circle(goal.state.pos[0].tolist(), goal.shape.radius, color="#7fd17f", alpha=0.7))
    L, W = scn.package_length, scn.package_width
    crate = Rectangle((0, 0), L, W, color="#d9534f")
    ax.add_patch(crate)
    robots = [ax.add_patch(Circle((0, 0), scn.agent_radius * 1.5, color="#f0a020" if b else "#1f5fbf"))
              for b in broken]
    title = ax.set_title("", fontsize=9)

    def draw(i):
        f = frames[i]
        crate.set_xy((f["crate"][0] - L / 2, f["crate"][1] - W / 2))
        crate.set_color("#2e9e44" if f["on_goal"] else "#d9534f")
        for c, pos in zip(robots, f["robots"]):
            c.center = pos
        title.set_text(f"{args.id}  |  {args.who}" + (f"  |  {args.n_faulty} {args.fault_mode}" if args.n_faulty else "") + f"  |  step {i}" + ("  DELIVERED" if f["on_goal"] else ""))
        return [crate, *robots, title]

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=30, blit=False, repeat=False)
    if args.save:
        anim.save(args.save, writer=PillowWriter(fps=30))
        print("saved", args.save, f"({len(frames)} steps)")
    else:
        plt.show()


if __name__ == "__main__":
    main()
