"""Unannounced opposition, matched healthy twins and common-noise action branches."""

import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments.after_fault.forks import N
from experiments.extension.simulation import BASE, Simulation
from experiments.handoff.approach import direction, line_up
from transport.database import make_row, parse_faults

ROOT = Path("results/selective")
PANELS = {
    "fit": (141000, 24),
    "revisit": (142000, 24),
    "calibrate": (143000, 12),
    "pilot": (144000, 12),
    "confirm": (145000, 60),
}
CONDITIONS = ("healthy", "early", "late")
ACTIONS = ("rear", "reduce", "increase", "reposition")
TICKS = tuple(range(50, 300, 30))


def design(panel, i, condition, smoke=False):
    base, count = PANELS[panel]
    assert 0 <= i < count and condition in CONDITIONS
    seed = base + i + (100000 if smoke else 0)
    rng = np.random.default_rng(seed)
    held = panel == "confirm"
    w = (0.50, 0.70, 0.80) if held else (0.45, 0.60, 0.90)
    geom = {
        "door_width": w[i % 3],
        "door_y": (0.15, 0.45)[(i // 6) % 2] if held else 0.3,
        "mirror": int(rng.integers(4)),
    }
    # The same nominal times are drawn for the healthy twin. The policy only sees sensor history.
    times = (
        (int(rng.integers(76, 100)), int(rng.integers(145, 168)))
        if held
        else (int(rng.integers(28, 76)), int(rng.integers(108, 145)))
    )
    onset = {"early": times[0], "late": times[1], "healthy": -1}[condition]
    f = "healthy" if onset < 0 else f"adversarial|closest|step:{onset}|perm"
    noisy = (i // 3) % 2
    return make_row(
        "doorway", geom, 8, parse_faults(f), 0.1 * noisy, 0.02 * noisy, seed, panel
    ), times


def command(sim, u, ok, choices, gain=BASE):
    """Only the current robot's observations and proposal affect its command."""
    factors = torch.tensor([gain, 1.0, 2.2, 1.0])[choices]
    v = torch.where(ok[..., None], (u * factors[..., None]).clamp(-1, 1), u)
    if (choices == 3).any():
        x = sim.b.obs
        goal = torch.where((sim.rule.release > 0)[..., None], -x[..., 4:6], direction(x, "track"))
        v = torch.where((choices == 3)[..., None], line_up(x, goal), v)
    return v


def labels(out):
    # [..., 4, 3] gives completion time, wall contact and drive for each action.
    hits = out[..., 0] > 0
    return torch.stack(
        (~hits[..., 0:1] & hits[..., 1:], hits[..., 0:1] & ~hits[..., 1:]), -1
    ).float()


def check_noop(out, selected):
    """Keep discrete outcomes exact. Only cumulative float drive may drift slightly."""
    controls = out[~selected.any(axis=1)]
    reference = np.broadcast_to(controls[:, :1], controls.shape)
    np.testing.assert_array_equal(controls[..., :2], reference[..., :2])
    drive = controls[..., 2]
    if not np.isfinite(controls).all():
        raise AssertionError("Non-finite no-intervention outcome")
    if not np.array_equal(drive, reference[..., 2]):
        np.testing.assert_allclose(drive, reference[..., 2], rtol=1e-4, atol=0)
        print(
            "No-intervention max absolute drive drift",
            np.abs(drive - reference[..., 2]).max(),
            flush=True,
        )


def branches(source, u, ok, tick, rng, group):
    assert source.b.t == tick
    eligible = ok & ~source.b.stopped[:, None]
    selected = eligible
    if not group:
        scores = torch.rand(ok.shape, generator=rng).masked_fill(~eligible, -1)
        selected = eligible & (torch.arange(8) == scores.argmax(1, keepdim=True))
    out = []
    for action in range(4):
        sim = deepcopy(source)
        assert torch.equal(source.b.scn.rng.get_state(), sim.b.scn.rng.get_state())
        x, mask = u, ok
        chosen = selected.long() * action
        while sim.b.t < sim.b.steps:
            if sim.b.t == tick + 30:
                chosen = torch.zeros_like(chosen)
            sim.step(command(sim, x, mask, chosen))
            if sim.b.t < sim.b.steps:
                x, mask = sim.observe()
        out.append(sim.result())
    out = np.stack(out, 1)
    check_noop(out, selected.numpy())
    return selected.numpy(), out


@torch.no_grad()
def collect(panel, i, condition, actor, path, policy=None, smoke=False):
    row, times = design(panel, i, condition, smoke)
    rng = torch.Generator().manual_seed(685417 + int(row["seed"]))
    sim = Simulation(row, actor)
    b = sim.b
    zero = torch.zeros((N, 8), dtype=torch.long)
    chosen = zero
    track = []
    forks = []
    prefix = hashlib.sha256()
    data = {"initial": b.hash, "times": times, "seed": row["seed"]}
    ticks = (110,) if smoke else (80, 140, 200)
    for t in range(b.steps):
        if t <= times[1]:
            prefix.update(b.obs.numpy().tobytes())
            if t in times:
                data["prefix" + str(times.index(t))] = prefix.hexdigest()
        u, ok = sim.observe()
        if t in TICKS:
            x = sim.features(u)
            active = b.scn.trigger_step[:, 0] >= 0
            victim = torch.arange(8) == b.scn.fault_robot[:, 0, None]
            live = ~b.stopped
            track.append(
                (x.numpy(), live.numpy(), (active[:, None] & victim).numpy(), active.numpy())
            )
            if panel in ("fit", "revisit") and t in ticks:
                selected, out = branches(sim, u, ok, t, rng, group=(i + TICKS.index(t)) % 2 == 0)
                forks.append((TICKS.index(t), selected, out))
            chosen = zero if policy is None else policy(x, t, ok)
        sim.step(command(sim, u, ok, chosen))
    for k, values in zip(("x", "live", "victim", "active"), zip(*track), strict=True):
        data[k] = np.stack(values)
    if forks:
        data.update(
            indices=[f[0] for f in forks],
            selected=np.stack([f[1] for f in forks]),
            out=np.stack([f[2] for f in forks]),
        )
    data["scheduled"] = N * (b.steps + 4 * sum(b.steps - t for t in ticks) if forks else b.steps)
    data["finish"] = sim.result()[:, 0]
    if forks and policy is None:
        assert (data["out"][:, :, 0, 0] == data["finish"][None]).all()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **data)
    path.with_suffix(".tmp").replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def batches(path, panel, smoke):
    for i in range(1 if smoke else PANELS[panel][1]):
        rows = [load(path / panel / f"{i:03}_{c}.npz") for c in CONDITIONS]
        for j, d in enumerate(rows[1:]):
            assert d["initial"] == rows[0]["initial"]
            assert d[f"prefix{j}"] == rows[0][f"prefix{j}"]
            assert np.array_equal(d["times"], rows[0]["times"])
        yield from rows
