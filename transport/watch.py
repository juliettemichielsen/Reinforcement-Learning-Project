"""Watch the Transport task without pyglet (works on Python 3.14).

  python -m transport.watch                     -> random robots
  python -m transport.watch --policy push       -> simple hand-coded pushers
  python -m transport.watch --policy push --n_faulty 2 --fault_mode frozen
  python -m transport.watch --policy push --save demo.gif   (save instead of showing)
  python -m transport.watch --run B --n_faulty 1           (play a trained policy from runs/B)

Green circle = goal, square = package, blue = healthy robot, red X = faulty robot.
"""
import argparse
import json
import os
import torch
import vmas

from transport.faulty_transport import FaultyTransport


def push_policy(agent, pkg):
    """Go around to the far side of the package, then push it toward the goal."""
    dg = pkg.goal.state.pos - pkg.state.pos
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


def main():
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle, Rectangle

    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="random", choices=["random", "push"])
    p.add_argument("--n_faulty", type=int, default=0)
    p.add_argument("--fault_mode", default="frozen", choices=["random", "frozen", "adversarial"])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--save", default=None, help="e.g. demo.gif")
    p.add_argument("--run", default=None, help="trained run name inside runs/ (overrides --policy)")
    args = p.parse_args()

    trained = None
    obs_faults = False
    if args.run:
        from tensordict import TensorDict
        from tensordict.nn import set_interaction_type, InteractionType
        from transport.train import make_env as make_train_env, make_policy
        run_dir = os.path.join("runs", args.run)
        cfg = argparse.Namespace(**json.load(open(os.path.join(run_dir, "config.json"))))
        obs_faults = cfg.obs_faults
        spec_env = make_train_env(cfg, 1, "cpu")
        net = make_policy(spec_env, cfg, "cpu")
        net.load_state_dict(torch.load(os.path.join(run_dir, "policy.pt"), map_location="cpu"))

        def trained(obs_list):
            obs = torch.stack(obs_list, dim=1)  # [1, n_agents, obs_dim]
            td = TensorDict({"agents": TensorDict({"observation": obs}, batch_size=obs.shape[:2])},
                            batch_size=[1])
            with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
                act = net(td).get(("agents", "action"))
            return [act[:, i] for i in range(act.shape[1])]

    env = vmas.make_env(scenario=FaultyTransport(), num_envs=1, device="cpu",
                        continuous_actions=True, n_agents=4, seed=args.seed,
                        n_faulty=args.n_faulty, fault_mode=args.fault_mode,
                        obs_faults=obs_faults)
    obs0 = env.reset()
    state_obs = {"obs": obs0}
    sc = env.scenario
    pkg = sc.packages[0]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal")
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ls="--", color="gray"))
    goal = Circle(pkg.goal.state.pos[0].tolist(), sc.packages[0].goal.shape.radius,
                  color="limegreen", alpha=0.4)
    ax.add_patch(goal)
    L, W = sc.package_length, sc.package_width
    box = Rectangle((0, 0), L, W, color="firebrick")
    ax.add_patch(box)
    robots = [Circle((0, 0), sc.agent_radius, color="royalblue") for _ in env.agents]
    for r in robots:
        ax.add_patch(r)
    marks = ax.scatter([], [], marker="x", color="red", s=60, zorder=5)
    title = ax.set_title("")
    state = {"t": 0, "reward": 0.0}

    def update(_):
        if trained is not None:
            acts = trained(state_obs["obs"])
        else:
            acts = [env.get_random_action(a) if args.policy == "random" else push_policy(a, pkg)
                    for a in env.agents]
        obs, rews, dones, info = env.step(acts)
        state_obs["obs"] = obs
        state["t"] += 1
        state["reward"] += rews[0].item()
        px, py = pkg.state.pos[0].tolist()
        box.set_xy((px - L / 2, py - W / 2))
        box.set_color("green" if info[0]["success"][0] > 0.5 else "firebrick")
        goal.center = pkg.goal.state.pos[0].tolist()
        faulty_xy = []
        for i, (a, r) in enumerate(zip(env.agents, robots)):
            r.center = a.state.pos[0].tolist()
            if sc.faulty[0, i]:
                faulty_xy.append(a.state.pos[0].tolist())
        marks.set_offsets(faulty_xy if faulty_xy else [[float("nan"), float("nan")]])
        done = info[0]["success"][0] > 0.5
        title.set_text(f"step {state['t']}  reward {state['reward']:.1f}"
                       + ("  SUCCESS" if done else ""))
        if done or state["t"] >= args.steps:
            if anim.event_source is not None:
                anim.event_source.stop()
        return [box, goal, marks, title, *robots]

    anim = FuncAnimation(fig, update, frames=args.steps, interval=30, blit=False, repeat=False)
    if args.save:
        anim.save(args.save, fps=30)
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
