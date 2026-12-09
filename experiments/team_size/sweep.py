"""Team-size and fault-count sweep (no training needed).

Every robot runs the same small network on its own 11 local observations,
so a policy trained with 4 robots can drive a team of 6 or 8 unchanged.
This script tests saved policies on bigger teams with more broken robots.

Questions it answers:
  * How does delivery change with team size and number of broken robots?
  * Where does delivery collapse (the "impossible" boundary)?
  * Is the fault-trained team better or worse than the healthy-trained one there?

Usage (from the repository root):
  python -m experiments.team_size.sweep                       # crate mass fixed at 10 (repo default)
  python -m experiments.team_size.sweep --scale_mass          # crate mass grows with team (10 per 4 robots)
  python -m experiments.team_size.sweep --runs baseline --sizes 4 8 --episodes 100   # quick look

Writes results/team_size/sweep[_scaled].csv and a heatmap figure.
"""
import argparse
import csv
import json
import os

import torch
from tensordict.nn import InteractionType, set_interaction_type

from transport.train import make_env, make_policy


def delivery_rate(run, n_agents, n_faulty, mode, episodes, mass, device):
    cfg = argparse.Namespace(**json.load(open(os.path.join("runs", run, "config.json"))))
    cfg.n_agents, cfg.fault_mode = n_agents, mode
    env = make_env(cfg, episodes, device, n_faulty=n_faulty, package_mass=mass)
    policy = make_policy(env, cfg, device)
    policy.load_state_dict(torch.load(os.path.join("runs", run, "policy.pt"), map_location=device))
    with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
        td = env.rollout(cfg.max_steps, policy, break_when_any_done=False, auto_reset=True)
    success = td.get(("next", "agents", "info", "success"))[..., 0, 0] > 0.5
    return success.any(dim=1).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["baseline", "fault_trained"])
    p.add_argument("--sizes", nargs="+", type=int, default=[4, 6, 8])
    p.add_argument("--modes", nargs="+", default=["frozen", "random", "adversarial"])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--scale_mass", action="store_true",
                   help="crate mass = 10 * team_size / 4 (repo default is 10), so each robot carries the same share")
    args = p.parse_args()
    device = torch.device("cpu")

    out_dir = os.path.join("results", "team_size")
    os.makedirs(out_dir, exist_ok=True)
    tag = "sweep_scaled" if args.scale_mass else "sweep"
    rows = []
    for run in args.runs:
        for n in args.sizes:
            mass = 10 * n / 4 if args.scale_mass else 10
            for mode in args.modes:
                for k in range(0, n // 2 + 1):  # up to half the team broken
                    if k == 0 and mode != args.modes[0]:
                        rows.append({**[r for r in rows if r["run"] == run and r["n_agents"] == n
                                        and r["n_faulty"] == 0][0], "fault_mode": mode})
                        continue
                    rate = delivery_rate(run, n, k, mode, args.episodes, mass, device)
                    rows.append(dict(run=run, n_agents=n, n_faulty=k, fault_mode=mode,
                                     crate_mass=mass, delivery=round(rate, 3)))
                    print(f"{run:>14} | {n} robots | {k} broken | {mode:>11} | "
                          f"mass {mass:5.1f} | delivery {rate:.2f}", flush=True)

    csv_path = os.path.join(out_dir, f"{tag}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(args.runs), len(args.modes),
                             figsize=(3.6 * len(args.modes), 3.0 * len(args.runs)), squeeze=False)
    kmax = max(args.sizes) // 2
    for i, run in enumerate(args.runs):
        for j, mode in enumerate(args.modes):
            grid = torch.full((len(args.sizes), kmax + 1), float("nan"))
            for r in rows:
                if r["run"] == run and r["fault_mode"] == mode:
                    grid[args.sizes.index(r["n_agents"]), r["n_faulty"]] = r["delivery"]
            ax = axes[i][j]
            im = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            for a in range(grid.shape[0]):
                for b in range(grid.shape[1]):
                    if not torch.isnan(grid[a, b]):
                        ax.text(b, a, f"{grid[a, b]:.2f}", ha="center", va="center",
                                color="white" if grid[a, b] < 0.6 else "black", fontsize=8)
            ax.set_xticks(range(kmax + 1))
            ax.set_yticks(range(len(args.sizes)), [str(s) for s in args.sizes])
            ax.set_xlabel("broken robots")
            ax.set_ylabel("team size")
            ax.set_title(f"{run} | {mode}", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="delivery rate (300 steps)")
    fig_path = os.path.join(out_dir, f"{tag}.png")
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    print("saved", csv_path, "and", fig_path)


if __name__ == "__main__":
    main()
