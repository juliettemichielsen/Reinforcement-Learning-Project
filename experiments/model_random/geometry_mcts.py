"""Paired Section 8 pilot of post-fault MCTS with frozen MAPPO actors."""
import argparse
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from experiments.model_random import geometry_analysis as analysis
from experiments.model_random import geometry_noise as geo

MILESTONES = {"doorway": "door_entry", "corner": "turn_entry"}
ANGLES = (0, -25, 25)
CLEAN = "action=0.00;state=0.00"
BLOCK = 5
DEPTH = 3
RECOVERY_ACTIONS = 40
BATCH_SIZE = 5


@dataclass
class Node:
    visits: int = 0
    total: float = 0.
    children: dict = field(default_factory=dict)

    @property
    def value(self):
        return self.total / self.visits


def choose(simulate, budget):
    """Open-loop UCT over sequences of actor action rotations."""
    root = Node()
    for _ in range(budget):
        node = root
        path, choices = [node], []
        while len(choices) < DEPTH:
            untried = next((a for a in ANGLES if a not in node.children), None)
            if untried is not None:
                child = node.children[untried] = Node()
                choices.append(untried)
                path.append(child)
                break
            action, node = max(node.children.items(), key=lambda item:
                               item[1].value + math.sqrt(2 * math.log(node.visits) / item[1].visits))
            choices.append(action)
            path.append(node)
        score = simulate(choices + [0] * (DEPTH - len(choices)))
        for item in path:
            item.visits += 1
            item.total += score
    # Keep the actor's action if the best alternative only ties it.
    return max(root.children, key=lambda a: (root.children[a].value, a == 0))


def scenario(env):
    return env.base_env._env.scenario


def steer(env, action, scene, degrees):
    if degrees:
        proposed = action[env.action_key][scene]
        angle = math.radians(degrees)
        cos, sin = math.cos(angle), math.sin(angle)
        x, y = proposed.unbind(-1)
        rotated = torch.stack((cos*x - sin*y, sin*x + cos*y), dim=-1)
        spec = env.full_action_spec_unbatched[env.action_key]
        proposed.copy_(rotated.clamp(spec.space.low, spec.space.high))


class Planner:
    def __init__(self, scene, budget):
        self.scene = scene
        self.budget = budget
        self.plans = self.extra_steps = self.overrides = 0
        self.seconds = 0.
        self.expected = None
        self.verified = False
        self.angle = 0

    def plan(self, env, action, policy, cadence):
        scene = self.scene
        limit = min(DEPTH * BLOCK, cadence)
        start = scenario(env)._dist_left()[scene].item()

        def simulate(choices):
            ghost = deepcopy(env)
            state = action.clone()
            for step in range(limit):
                if step:
                    state = policy(state)
                steer(ghost, state, scene, choices[step // BLOCK])
                state = ghost.step(state)["next"]
                self.extra_steps += 1
                if scenario(ghost).packages[0].on_goal[scene]:
                    return 1 + (limit - step - 1) / limit
            distance = scenario(ghost)._dist_left()[scene].item()
            return max(-1., min(.99, (start - distance) / max(start, .1)))

        with torch.random.fork_rng(devices=[]):
            return choose(simulate, self.budget)

    def apply(self, env, action, policy):
        sc = scenario(env)
        s = self.scene
        if int(sc.applied_steps[s]) != geo.DURATION:
            return
        t = int(sc.t[s])
        elapsed = t - int(sc.first_applied[s]) - geo.DURATION
        left = min(RECOVERY_ACTIONS - elapsed, geo.MAX_STEPS[sc.ENV] - t)
        if elapsed < 0 or left <= 0:
            return
        if elapsed % BLOCK == 0:
            start = perf_counter()
            self.angle = self.plan(env, action, policy, left)
            self.seconds += perf_counter() - start
            self.plans += 1
        steer(env, action, s, self.angle)
        self.overrides += self.angle != 0
        if not self.verified:
            with torch.random.fork_rng(devices=[]):
                ghost = deepcopy(env)
                shadow = ghost.step(action.clone())["next"]
                self.expected = self.snapshot(ghost, shadow)

    def snapshot(self, env, state):
        sc = scenario(env)
        pkg = sc.packages[0]
        return (state["agents", "observation"][self.scene].clone(),
                pkg.state.pos[self.scene].clone(), pkg.state.vel[self.scene].clone(),
                pkg.on_goal[self.scene].clone())

    def check_step(self, env, state):
        if self.expected is not None:
            for real, expected in zip(self.snapshot(env, state), self.expected):
                if not torch.allclose(real, expected, atol=1e-6, rtol=1e-6):
                    raise RuntimeError("Planner fork did not reproduce the live VMAS step")
            self.expected = None
            self.verified = True


def select_cases(manifest, split, environments, count):
    for env in environments:
        eligible = geo.read_manifest(manifest, env=env, robots=4, split=split, faults="healthy", noise=CLEAN)
        # Spread a fixed-size sample across the manifest using only mission IDs.
        ordered = sorted(eligible, key=lambda row: hashlib.sha256(row["id"].encode()).digest())
        if len(ordered) < count:
            raise ValueError(f"{env}: only {len(ordered)} eligible {split} missions")
        yield from ordered[:count]


def pilot(args):
    seeds = analysis.DB_V2_SEEDS
    cases = list(select_cases(args.manifest, args.split, args.envs, args.missions))
    root = Path("results/model_random/geometry_noise/db_v2_test")
    expected = {}
    if args.split == "test":
        for env in args.envs:
            for row in analysis.read(root / env / "episodes.csv"):
                if (row["arm"], row["event"], row["hold"], row["noise"]) == (
                        "control", MILESTONES[env], "75", CLEAN):
                    expected[row["who"], row["id"], int(row["episode"])] = row

    for env in args.envs:
        for seed in seeds:
            folder = Path("runs", f"geo_v2_{env}_control_s{seed}")
            if not (folder / "policy.pt").is_file():
                raise ValueError(f"Missing frozen control checkpoint in {folder}")
            cfg = json.loads((folder / "config.json").read_text())
            if (cfg.get("geometry_noise_arm"), cfg.get("seed"), cfg.get("manifest_sha256")) != (
                    "control", seed, analysis.DB_V2_MANIFEST_SHA256):
                raise ValueError(f"{folder}: expected the matched DB-v2 control checkpoint")
    records = []
    for row in cases:
        env = row["env"]
        condition = dict(episodes=BATCH_SIZE, event=MILESTONES[env], angle=90, hold=75)
        for seed in seeds:
            who = f"geo_v2_{env}_control_s{seed}"
            original, _ = geo.rollout(row, who, **condition)
            for s in range(args.scenes):
                baseline = original[s]
                if args.split == "test":
                    saved = expected[who, row["id"], s]
                    for col in ("delivered", "first_applied", "exposure_steps", "capped_time"):
                        if int(saved[col]) != baseline[col]:
                            raise RuntimeError(f"Saved baseline disagrees for {row['id']}, {who}, scene {s}: {col}")
                planner = Planner(s, args.budget)
                planned, _ = geo.rollout(row, who, **condition, planner=planner)
                planned = planned[s]
                if planned["first_applied"] != baseline["first_applied"]:
                    raise RuntimeError("A paired rollout diverged before planning could begin")
                records.append(dict(env=env, split=args.split, event=MILESTONES[env], who=who,
                                    seed=seed, mission=row["id"], scene=s,
                                    delivered_mappo=baseline["delivered"],
                                    delivered_mcts=planned["delivered"],
                                    capped_mappo=baseline["capped_time"],
                                    capped_mcts=planned["capped_time"],
                                    exposure_steps=baseline["exposure_steps"],
                                    plans=planner.plans, modified_actions=planner.overrides,
                                    simulated_steps=planner.extra_steps,
                                    planning_seconds=planner.seconds))
                print(f"{env} {row['id']} seed {seed} scene {s} | "
                      f"delivery {baseline['delivered']} → {planned['delivered']} | "
                      f"{planner.plans} plans, {planner.seconds:.2f} s planning", flush=True)
    return records


def summarize(rows, environments):
    summary = []
    for env in environments:
        pairs = [r for r in rows if r["env"] == env]
        seeds = [{"seed": seed, "rows": [r for r in pairs if r["seed"] == seed]}
                 for seed in analysis.DB_V2_SEEDS]
        for seed in seeds:
            seed["delta"] = 100 * mean(r["delivered_mcts"] - r["delivered_mappo"]
                                       for r in seed["rows"])
        summary.append(dict(env=env, pairs=len(pairs), planned_pairs=sum(r["plans"] > 0 for r in pairs),
                            mappo_delivery_pct=100 * mean(r["delivered_mappo"] for r in pairs),
                            mcts_delivery_pct=100 * mean(r["delivered_mcts"] for r in pairs),
                            gain_pp=mean(s["delta"] for s in seeds),
                            capped_actions_saved=mean(r["capped_mappo"] - r["capped_mcts"]
                                                      for r in pairs),
                            recovered=sum(r["delivered_mcts"] > r["delivered_mappo"] for r in pairs),
                            regressed=sum(r["delivered_mcts"] < r["delivered_mappo"] for r in pairs),
                            mean_planning_seconds=mean(r["planning_seconds"] for r in pairs),
                            **{f"gain_s{s['seed']}_pp": s["delta"] for s in seeds}))
    return summary


def plot(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.45), layout="constrained")
    labels = [row["env"].capitalize() for row in rows]
    x = range(len(rows))
    for ax, field, title, axis in (
        (axes[0], "gain_pp", "Paired delivery gain", "Percentage points"),
        (axes[1], "capped_actions_saved", "Paired time saved", "Actions"),
    ):
        ax.bar(x, [row[field] for row in rows], width=.50, color="#00836a", zorder=2)
        ax.axhline(0, color="#64748b", lw=.8)
        ax.grid(axis="y", alpha=.2)
        ax.set(xticks=list(x), xticklabels=labels, title=title, ylabel=axis)
        ax.spines[["right", "top"]].set_visible(False)
    for i, row in enumerate(rows):
        axes[0].scatter([i-.10, i, i+.10],
                        [row[f"gain_s{seed}_pp"] for seed in analysis.DB_V2_SEEDS],
                        color="#23384a", s=17, zorder=3)
    fig.suptitle("MAPPO + MCTS after fault release vs. frozen MAPPO")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--envs", nargs="+", choices=MILESTONES, default=list(MILESTONES))
    parser.add_argument("--missions", type=int, default=2, help="Missions per geometry")
    parser.add_argument("--scenes", type=int, default=2, help="Scenes per mission")
    parser.add_argument("--budget", type=int, default=9, help="Tree simulations per replan")
    parser.add_argument("--manifest", type=Path, default=Path("results/database/manifest.csv"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (0 < args.scenes <= BATCH_SIZE and args.missions > 0 and args.budget >= len(ANGLES)):
        parser.error("Use 1–5 scenes, positive missions and at least three simulations.")
    if len(args.envs) != len(set(args.envs)):
        parser.error("Specify each geometry once.")
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != analysis.DB_V2_MANIFEST_SHA256:
        parser.error("Use the corrected DB-v2 manifest.")
    torch.set_num_threads(1)
    out = args.out or Path("results/model_random/geometry_noise/db_v2_mcts", args.split)
    if out.exists():
        parser.error(f"Choose a new output directory: {out}")
    rows = pilot(args)
    out.mkdir(parents=True)
    protocol = dict(vars(args), hold=75, angle_bound=90, block=BLOCK, depth=DEPTH,
                    recovery_actions=RECOVERY_ACTIONS, rotations=ANGLES, seeds=analysis.DB_V2_SEEDS)
    (out / "protocol.json").write_text(json.dumps(protocol, default=str, indent=2) + "\n")
    summary = summarize(rows, args.envs)
    analysis.write(out / "paired_episodes.csv", rows)
    analysis.write(out / "mcts_summary.csv", summary)
    plot(out / "mcts_vs_mappo.png", summary)
    print(f"Saved {out / 'mcts_summary.csv'}")


if __name__ == "__main__":
    main()
