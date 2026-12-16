"""Matched retention limits on corner imitation, with common expert-only warm-up."""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from experiments.handoff import demos, learn
from experiments.handoff.common import teacher
from experiments.longrun import base, score
from experiments.longrun.report import digest
from experiments.matched import train

ARMS = ("ours", "dagger", "clone")
CAPS = (32000, 128000, 512000)
ROOT = Path("results/supervision")


def allocation(limit, rounds=400, warm=16000):
    assert rounds > 5 and limit >= warm

    def chunks(total, n):
        return [(i + 1) * total // n - i * total // n for i in range(n)]

    return chunks(warm, 5) + chunks(limit - warm, rounds - 5)


class Labels:
    """Capture pre-step teacher targets. Discard padding and overridden actions after stepping."""

    def __init__(self, model):
        self.model = model
        self.items = []
        self.queries = 0

    def __call__(self, b):
        if b.t % 2:
            return None
        u = teacher(b, self.model.base)
        self.queries += b.n * b.k
        g = (~b.scn._before_turn())[:, None, None].expand(-1, b.k, 1)
        example = torch.cat((b.obs, u, g.float()), -1)

        def record(valid):
            self.items.append(example[valid])

        return record


def imitate(model, opt, data, steps):
    for _ in range(steps):
        loss = demos.imitation(model, data[torch.randint(len(data), (512,))])
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite imitation loss")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.pi.parameters(), 1.0)
        opt.step()


def fit(arm, seed, limit, root=ROOT, smoke=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    name = "corner"
    path = root / arm / f"s{seed}" / str(limit)
    if (path / "done.json").exists():
        return json.loads((path / "done.json").read_text())
    path.mkdir(parents=True, exist_ok=True)
    rate = json.loads(
        (train.ROOT / "chosen" / name / f"{train.CLONES.get(arm, arm)}.json").read_text()
    )["rate"]
    m = train.build(name, arm)
    opts = train.optimizers(m, arm, rate)
    expert = torch.optim.Adam(m.pi.parameters(), lr=0.002) if arm == "ours" else opts[0]
    schedule = train.schedule(name, seed)
    if smoke:
        schedule = schedule[:6]
    n = 4 if smoke else base.N[name]
    budgets = allocation(limit, len(schedule), 80 if smoke else 16000)
    state = base.resume(path, m, opts)
    assert state.get("limit", limit) == limit and state.get("rate", rate) == rate
    history = state.get("history", [])
    memory = state.get("memory", torch.empty(0, 16))
    assert len(memory) == sum(budgets[: len(history)]) and len(history) == state["i"]
    elapsed = history[-1]["seconds"] if history else 0
    t0 = time.monotonic()
    marks = train.marks(name)
    with (path / "progress.jsonl").open("w") as f:
        for rec in history:
            print(json.dumps(rec), file=f)
        for i in range(len(history), len(schedule)):
            row = schedule[i]
            assert row["split"] == "train"
            info = {}
            if arm == "ours" and i >= 5:
                obs = Labels(m)
                rollout, metrics = learn.rollout(m, row, n, observe=obs)
                data = torch.cat(obs.items)
                queries = obs.queries
                info.update(success=metrics[0], live=metrics[2])
            else:
                data, sr = demos.collect(
                    m, row, n, 0 if arm == "clone" else i, stats=info, record_stride=2
                )
                info["success"] = sr
                queries = n * base.H[name] * base.K[name]
            assert len(data) >= budgets[i]
            # Sampling uses a separate random stream and never perturbs rollout exploration.
            gen = torch.Generator().manual_seed(900000 + seed * 1000 + i)
            keep = data[torch.randperm(len(data), generator=gen)[: budgets[i]]]
            memory = torch.cat([memory, keep])
            if arm == "ours" and i >= 5:
                updates, info["kl"], info["loss"] = learn.update(m, rollout, *opts, memory, 8)
            else:
                updates = 0 if i < 4 else 2 if smoke else 1000 if i == 4 else 100
                imitate(m, expert, memory, updates)
            rec = {
                "i": i + 1,
                "mission": row["id"],
                "start": row["seed"],
                "queries": queries,
                "available": len(data),
                "labels": len(keep),
                "switch_labels": len(keep) if arm == "ours" else 0,
                "scheduled": n * base.H[name],
                "updates": updates,
                "seconds": elapsed + time.monotonic() - t0,
                **info,
            }
            print(json.dumps(rec, allow_nan=False), file=f, flush=True)
            history.append(rec)
            if i + 1 in marks:
                j = marks[i + 1]
                base.atomic(
                    {
                        "weights": m.state_dict(),
                        "arm": arm,
                        "seed": seed,
                        "cap": limit,
                        "index": j,
                        "env": name,
                        "steps": (i + 1) * n * base.H[name],
                        "labels": len(memory),
                    },
                    path / f"c{j:02}.pt",
                )
            if (i + 1) % 25 == 0 or i + 1 == len(schedule):
                base.state(
                    path, i + 1, m, opts, memory=memory, rate=rate, limit=limit, history=history
                )
    totals = {
        k: sum(x[k] for x in history)
        for k in ("queries", "scheduled", "live", "updates", "labels", "switch_labels")
    }
    assert totals["labels"] == limit
    train.write(path / "done.json", totals)
    return totals


def evaluate(arm, seed, limit, root=ROOT, smoke=False):
    path = root / arm / f"s{seed}" / str(limit)
    assert (path / "done.json").exists()
    m = train.build("corner", arm)
    for j in [1] if smoke else range(1, 65):
        p = path / f"c{j:02}.pt"
        d = torch.load(p, map_location="cpu", weights_only=True)
        assert (d["arm"], d["seed"], d["cap"], d["index"]) == (arm, seed, limit, j)
        m.load_state_dict(d["weights"])
        loaded = m.eval(), digest(p)
        # Development curves are independent of the original learning-rate search.
        rows = score.panel("corner")
        if smoke:
            rows = rows[:1]
        elif j == 64:
            rows = rows + train.missions("corner", ["test", "heldout"])
        dest = path / f"eval{j:02}.jsonl"
        if dest.exists():
            continue
        with dest.with_suffix(".tmp").open("w") as f:
            for row in rows:
                n = 4 if smoke else 32 if row["split"] == "dev" else 100
                d = score.episode(row, arm, seed, j, n, loaded=loaded)
                print(json.dumps(d, allow_nan=False), file=f)
        dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=range(5))
    parser.add_argument("cap", type=int, choices=CAPS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    a = parser.parse_args()
    args = (a.arm, a.seed, 160 if a.smoke else a.cap, ROOT / "smoke" if a.smoke else ROOT, a.smoke)
    print(fit(*args), flush=True)
    if a.evaluate:
        evaluate(*args)
