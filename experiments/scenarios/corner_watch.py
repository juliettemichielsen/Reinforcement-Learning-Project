"""Watch one corner episode as an animation.

    python -m experiments.scenarios.corner_watch                            # hand-written pusher, opens a window
    python -m experiments.scenarios.corner_watch --who baseline             # trained open-floor team (cannot see walls)
    python -m experiments.scenarios.corner_watch --who corner_path          # a team trained in the corner
    python -m experiments.scenarios.corner_watch --id corner_w0.70_e0.45_l0.50_m1_s2   # long crate, tight exit
    python -m experiments.scenarios.corner_watch --n_faulty 1 --fault_mode frozen       # one broken robot
    python -m experiments.scenarios.corner_watch --save corner.gif          # save instead of showing

Blue = robots, orange = broken robot, red = crate (turns green on the goal), green circle = goal, black = walls.
"""
import argparse

import torch

from experiments.scenarios.corner_check import corner_aim, load_run, push_towards
from transport.corner import make_corner_env


def record(sid, who, steps, faults):
    """Run one episode and return the scenario and a list of frames (positions per step)."""
    if who == "push":
        env = make_corner_env(sid, num_envs=1, max_steps=steps, torchrl=False, **faults)
        env.reset()
        scn = env.scenario
        agents = env.agents

        def step():
            env.step([push_towards(a, scn.packages[0], corner_aim(scn)) for a in agents])
    else:
        from tensordict.nn import InteractionType, set_interaction_type
        env, policy = load_run(who, sid, 1, steps, faults)
        scn = env.base_env._env.scenario
        agents = scn.world.agents
        state = {"td": env.reset()}

        def step():
            with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
                state["td"] = env.step(policy(state["td"]))["next"]

    pkg = scn.packages[0]
    frames = []
    for _ in range(steps):
        frames.append(dict(robots=[a.state.pos[0].tolist() for a in agents],
                           crate=pkg.state.pos[0].tolist(), rot=pkg.state.rot[0].item(),
                           on_goal=bool(pkg.on_goal[0]), faulty=scn.faulty[0].tolist()))
        if pkg.on_goal[0]:
            break
        step()
    return scn, frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", default="corner_w0.70_e0.70_l0.30_m0_s0", help="scenario ID")
    p.add_argument("--who", default="push", help="'push' or a run name in runs/")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--save", default=None, help="e.g. corner.gif")
    p.add_argument("--n_faulty", type=int, default=0, help="number of broken robots")
    p.add_argument("--fault_mode", default="adversarial", choices=["frozen", "random", "adversarial"])
    args = p.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.transforms import Affine2D

    faults = dict(n_faulty=args.n_faulty, fault_mode=args.fault_mode) if args.n_faulty else {}
    scn, frames = record(args.id, args.who, args.steps, faults)
    fig, ax = plt.subplots(figsize=(5, 5))
    lim = scn.y_hi
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for w in scn.walls:
        ax.add_patch(Circle(w.state.pos[0].tolist(), w.shape.radius, color="black"))
    goal = scn.packages[0].goal
    ax.add_patch(Circle(goal.state.pos[0].tolist(), goal.shape.radius, color="#7fd17f", alpha=0.7))
    L, W = scn.package_length, scn.package_width
    crate = ax.add_patch(Rectangle((-L / 2, -W / 2), L, W, color="#d9534f"))
    robots = [ax.add_patch(Circle((0, 0), scn.agent_radius * 1.5, color="#1f5fbf")) for _ in frames[0]["robots"]]
    title = ax.set_title("", fontsize=8)
    label = f"{args.id}  |  {args.who}" + (f"  |  {args.n_faulty} {args.fault_mode}" if args.n_faulty else "")

    def draw(i):
        f = frames[i]
        crate.set_transform(Affine2D().rotate(f["rot"]).translate(*f["crate"]) + ax.transData)
        crate.set_color("#2e9e44" if f["on_goal"] else "#d9534f")
        for c, pos, bad in zip(robots, f["robots"], f["faulty"]):
            c.center = pos
            c.set_color("#f0a020" if bad else "#1f5fbf")
        title.set_text(f"{label}\nstep {i}" + ("  DELIVERED" if f["on_goal"] else ""))
        return [crate, *robots, title]

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=30, blit=False, repeat=False)
    if args.save:
        anim.save(args.save, writer=PillowWriter(fps=30))
        print("saved", args.save, f"({len(frames)} steps)")
    else:
        plt.show()


if __name__ == "__main__":
    main()
