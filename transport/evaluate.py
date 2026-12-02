"""Evaluate trained policies against different numbers / kinds of faulty robots.

Example
  python -m transport.evaluate --runs baseline faults faults_oracle
  -> results/eval.csv and results/success_vs_faults.png

For each run and each fault mode, it forces exactly k robots to be faulty
(k = 0 .. n_agents-1) and reports success rate, mean steps-to-goal and mean
episode reward over --episodes episodes (deterministic policy).
"""
import argparse, csv, json, os
import torch
from tensordict.nn import set_interaction_type, InteractionType

from transport.train import make_env, make_policy


def evaluate_run(run_dir, fault_mode, k, episodes, device, max_steps=None):
    cfg = argparse.Namespace(**json.load(open(os.path.join(run_dir, "config.json"))))
    cfg.fault_mode = fault_mode
    if max_steps:
        cfg.max_steps = max_steps
    env = make_env(cfg, episodes, device, n_faulty=k)
    policy = make_policy(env, cfg, device)
    policy.load_state_dict(torch.load(os.path.join(run_dir, "policy.pt"), map_location=device))
    with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
        td = env.rollout(cfg.max_steps, policy, break_when_any_done=False,
                         auto_reset=True)
    # success flag per env per step: [episodes, T]
    succ = td.get(("next", "agents", "info", "success"))[..., 0, 0] > 0.5
    reached = succ.any(dim=1)
    first = torch.where(reached, succ.float().argmax(dim=1) + 1,
                        torch.full_like(reached, cfg.max_steps, dtype=torch.long))
    # reward accumulated up to (and including) the first success step
    rew = td.get(("next", "agents", "reward")).mean(-2).squeeze(-1)  # [episodes, T]
    t = torch.arange(rew.shape[1], device=rew.device).unsqueeze(0)
    ep_rew = (rew * (t < first.unsqueeze(1))).sum(1)
    return dict(success_rate=reached.float().mean().item(),
                mean_steps=first.float().mean().item(),
                mean_reward=ep_rew.mean().item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="run names inside runs/")
    p.add_argument("--fault_modes", nargs="+", default=["random", "frozen", "adversarial"])
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=None, help="override episode length")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    os.makedirs("results", exist_ok=True)

    rows = []
    for run in args.runs:
        run_dir = os.path.join("runs", run)
        n_agents = json.load(open(os.path.join(run_dir, "config.json")))["n_agents"]
        for mode in args.fault_modes:
            for k in range(n_agents):
                r = evaluate_run(run_dir, mode, k, args.episodes, device, args.max_steps)
                r.update(run=run, fault_mode=mode, n_faulty=k)
                rows.append(r)
                print(f"{run:>18} | {mode:>11} | k={k} | success {r['success_rate']:.2f} | "
                      f"steps {r['mean_steps']:6.1f} | reward {r['mean_reward']:8.2f}")

    with open("results/eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "fault_mode", "n_faulty",
                                          "success_rate", "mean_steps", "mean_reward"])
        w.writeheader()
        w.writerows(rows)

    try:
        import matplotlib.pyplot as plt
        modes = args.fault_modes
        fig, axes = plt.subplots(1, len(modes), figsize=(4 * len(modes), 3.2), sharey=True)
        axes = [axes] if len(modes) == 1 else axes
        for ax, mode in zip(axes, modes):
            for run in args.runs:
                rs = [r for r in rows if r["run"] == run and r["fault_mode"] == mode]
                ax.plot([r["n_faulty"] for r in rs], [r["success_rate"] for r in rs],
                        marker="o", label=run)
            ax.set_title(f"fault mode: {mode}")
            ax.set_xlabel("number of faulty robots")
            ax.set_xticks(range(n_agents))
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("success rate")
        axes[0].set_ylim(0, 1.02)
        axes[-1].legend()
        fig.tight_layout()
        fig.savefig("results/success_vs_faults.png", dpi=200)
        print("saved results/eval.csv and results/success_vs_faults.png")
    except ImportError:
        print("saved results/eval.csv (pip install matplotlib for the plot)")


if __name__ == "__main__":
    main()
