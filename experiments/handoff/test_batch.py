"""Compare every step, including the sampled noise and fault timing, with the original runner."""

import argparse

import torch

from experiments.handoff.batch import Batch
from experiments.handoff.common import MANIFEST, actor, door_redirect, weights
from transport.database import make_env, read_manifest
from transport.goal_redirect import redirect


def check(name, n, row, steps):
    fast = Batch(row, n)
    ref = make_env(row, num_envs=n, **{"obs_corner" if name == "corner" else "obs_door": True})
    obs = torch.stack(ref.reset(), 1)
    assert torch.equal(fast.obs, obs)
    layers = weights("baseline")
    for t in range(steps):
        act = actor((door_redirect if name == "doorway" else redirect)(obs), layers)
        obs = torch.stack(ref.step(list(act.unbind(1)))[0], 1)
        fast.step(act)
        s = ref.scenario
        for label, x, y in [
            ("obs", obs, fast.obs),
            ("crate", s.packages[0].state.pos, fast.pkg.state.pos),
            ("robots", torch.stack([a.state.pos for a in s.world.agents], 1), fast.pos),
            ("triggers", s.trigger_step, fast.scn.trigger_step),
            ("victim", s.fault_robot, fast.scn.fault_robot),
        ]:
            if not torch.equal(x, y):
                raise AssertionError(
                    (row["id"], t, label, (x - y).abs().max().item(), (x != y).sum().item())
                )
        assert torch.equal(s.packages[0].on_goal, fast.pkg.on_goal)
    print("PASS", row["id"], n, steps, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()
    torch.set_num_threads(1)
    for name, k, geom in [("doorway", 8, "w0.45"), ("corner", 4, "l0.50")]:
        rows = read_manifest(MANIFEST, env=name, robots=k, split="dev")
        for fault in (
            "random|closest|step:0",
            "healthy",
            "adversarial|closest|step:0",
            "frozen|closest|",
            "partial|",
        ):
            row = next(
                r
                for r in rows
                if geom in r["id"]
                and r["faults"].startswith(fault)
                and "a0.10" in r["id"]
                and ("step:0" not in r["faults"] if fault.startswith("frozen") else True)
            )
            check(name, args.episodes, row, min(args.steps, 300 if name == "doorway" else 500))
