"""Compare a complete, autoresetting rollout and the fast PPO objective to the original implementation."""

import torch

from experiments.database.fast import Collector
from experiments.handoff.common import missions
from experiments.longrun.plain import K, N, Plain
from transport.database import make_env


def check(name):
    row = next(
        r
        for r in missions(name, "dev")
        if r["faults"] == "random|closest|step:0|perm" and "a0.10" in r["id"]
    )
    n = N[name] // 4
    fast = Collector(row, n)
    env = make_env(row, num_envs=n, **{"obs_door" if name == "doorway" else "obs_corner": True})
    x = torch.stack(env.reset(), 1)
    s = env.scenario
    m = Plain(name)
    count = 0
    with torch.no_grad():
        for t in range(fast.steps):
            assert torch.equal(x, fast.obs), (t, "observation", float((x - fast.obs).abs().max()))
            assert torch.equal(s.faulty, fast.scn.faulty)
            u = m.act(fast)
            obs, r, _d, _info = env.step(list(u.unbind(1)))
            x = torch.stack(obs, 1)
            # VMAS 1.5.2 stores the reset RNG on the class, shared across these two envs.
            before = env.vmas_random_state.copy()
            R, G = fast.transition(u)
            env.vmas_random_state[:] = before
            assert torch.equal(G, s.packages[0].on_goal), (t, "goal")
            assert torch.equal(R, torch.stack(r, 1)), (
                t,
                "reward",
                float((R - torch.stack(r, 1)).abs().max()),
            )
            if G.any() and t + 1 < fast.steps:
                count += int(G.sum())
                if G.all():
                    env.reset(return_observations=False)
                else:
                    for i in G.nonzero().flatten().tolist():
                        env.reset_at(i, return_observations=False)
                new = env.get_from_scenario(
                    get_observations=True, get_infos=True, get_rewards=False, get_dones=True
                )[0]
                x[G] = torch.stack(new, 1)[G]
            assert torch.equal(x, fast.obs), (t, "next obs", float((x - fast.obs).abs().max()))
    assert count
    print("PASS", name, fast.steps, "steps", count, "resets", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for env in K:
        check(env)
