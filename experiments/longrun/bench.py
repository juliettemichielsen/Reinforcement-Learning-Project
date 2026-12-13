"""Paired CPU timing on copied weights and fixed PPO minibatches, separate from training."""

import json
import sys
import time
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from experiments.database import train as reference
from experiments.longrun.plain import Plain, loss, missions, rollout, train_row


def trial(name, count=3, batches=12):
    torch.set_num_threads(1)
    torch.manual_seed(73)
    cfg = SimpleNamespace(**json_config(name))
    rows = missions(name, "train")
    env = reference.build(rows[0], cfg, 1000, "cpu")
    fast = Plain(name)
    pi = reference.base.make_policy(env, cfg, "cpu")
    critic = reference.base.make_critic(env, cfg, "cpu")
    pi.load_state_dict({"module.0.module.0.params." + k: v for k, v in fast.pi.state_dict().items()})
    critic.load_state_dict({"module.params." + k: v for k, v in fast.v.state_dict().items()})
    env.close()
    ppo = reference.ClipPPOLoss(
        actor_network=pi,
        critic_network=critic,
        clip_epsilon=0.2,
        entropy_coeff=0.003,
        normalize_advantage=False,
    )
    ppo.set_keys(
        reward=("agents", "reward"),
        action=("agents", "action"),
        value=("agents", "state_value"),
        done=("agents", "done"),
        terminated=("agents", "terminated"),
    )
    ppo.make_value_estimator(reference.ValueEstimators.GAE, gamma=0.99, lmbda=0.9)

    def api(data):
        x, u, p, a, ret = data
        td = TensorDict(
            {
                ("agents", "observation"): x,
                ("agents", "action"): u,
                ("agents", "action_log_prob"): p,
                "advantage": a[..., None],
                "value_target": ret[..., None],
            },
            batch_size=x.shape[:1],
        )
        out = ppo(td)
        return out["loss_objective"] + out["loss_entropy"] + out["loss_critic"], out["kl_approx"]

    def check(data):
        torch.manual_seed(74)
        z, k = api(data)
        z.backward()
        torch.manual_seed(74)
        y, l = loss(fast, *data)
        y.backward()
        print("loss", name, float(z.detach()), float(y.detach()), "kl", float(k), float(l), flush=True)
        torch.testing.assert_close(z, y, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(k, l, rtol=1e-4, atol=1e-5)
        for a, b in [(pi, fast.pi), (critic, fast.v)]:
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-4)
            a.zero_grad()
            b.zero_grad()
        print("gradient parity PASS", name, flush=True)

    n = cfg.num_envs
    data, *_ = rollout(fast, train_row(name, 0, 0, rows[0]), n, steps=60)
    check([z[:1000] for z in data])

    def measure(mode, data, seed):
        model = ppo if mode == "reference" else fast
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        torch.manual_seed(seed)
        idx = [torch.randperm(len(data[0]))[:1000] for _ in range(batches)]
        start = time.perf_counter()
        for i, ix in enumerate(idx, 1):
            items = tuple(x[ix] for x in data)
            z, _ = api(items) if mode == "reference" else loss(fast, *items)
            optimizer.zero_grad()
            z.backward()
            for net in (pi, critic) if mode == "reference" else (fast.pi, fast.v):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            if i in (4 * (cfg.frames_per_batch // 1000), 20 * (cfg.frames_per_batch // 1000)):
                times[mode + f"_sgd{i}"] = time.perf_counter() - start
        return (time.perf_counter() - start) / batches

    for rep in range(count):
        scenario = next(
            r
            for r in rows
            if r["faults"]
            == ("healthy", "random|closest|step:0|perm", "adversarial|closest|step:0|perm")[rep % 3]
            and "a0.10" in r["id"]
        )
        order = ["reference", "fast"][:: 1 if rep % 2 == 0 else -1]
        times = {"env": name, "rep": rep, "scenario": scenario["id"]}
        for mode in order:
            torch.manual_seed(90 + rep)
            start = time.perf_counter()
            if mode == "reference":
                e = reference.build(scenario, cfg, 1001 + rep, "cpu")
                collector = reference.SyncDataCollector(
                    e,
                    pi,
                    device="cpu",
                    storing_device="cpu",
                    frames_per_batch=cfg.frames_per_batch,
                    total_frames=cfg.frames_per_batch,
                )
                td = next(iter(collector))
                collector.shutdown()
                e.close()
                for key in ("done", "terminated"):
                    td.set(
                        ("next", "agents", key),
                        td.get(("next", key)).unsqueeze(-1).expand_as(td["next", "agents", "reward"]),
                    )
                td.set(("next", "agents", "reward"), td["next", "agents", "reward"] * 0.1)
                with torch.no_grad():
                    ppo.value_estimator(
                        td,
                        params=ppo.critic_network_params,
                        target_params=ppo.target_critic_network_params,
                    )
                    a = td["advantage"]
                    ok = ~td["agents", "info", "faulty"].bool()
                    td.set(
                        "advantage", ((a - a[ok].mean()) / (a[ok].std() + 1e-8)).masked_fill(~ok, 0.0)
                    )
            else:
                data, _sr = rollout(fast, train_row(name, 0, rep, scenario), n)
            times[mode + "_collect"] = time.perf_counter() - start
        for mode in order:
            times[mode + "_update"] = measure(mode, data, 88 + rep)
        print(json.dumps(times), flush=True)


def json_config(name):
    with open(f"runs/ref_{name}/config.json") as f:
        return json.load(f)


if __name__ == "__main__":
    trial(
        sys.argv[1],
        int(sys.argv[2]) if len(sys.argv) > 2 else 4,
        int(sys.argv[3]) if len(sys.argv) > 3 else 12,
    )
