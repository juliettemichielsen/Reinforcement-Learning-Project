"""Shared actor and execution paths. Only MAPush and the teacher can read global geometry."""

import torch
from torch import nn

from experiments.handoff.common import SIZE, STRIDE, actor, routed, weights


def local(x, name):
    # All values here are derived independently by each robot from its 13 sensor values.
    knot = x[..., 11:13]
    p = x[..., 6:8] - knot
    goal = p - x[..., 4:6]
    if name == "doorway":
        flip = torch.cat((goal[..., :1], (knot + x[..., :2])[..., 1:]), -1).sign()
    else:
        flip = (knot + x[..., :2]).sign()
        flip = torch.stack([flip[..., 0], -flip[..., 1]], -1)
    rel = x[..., 6:8] * flip
    q = p * flip
    g = goal * flip
    # Signed lateral error, approach speed, robot location and crate-relative goal.
    features = torch.cat(
        (
            q,
            g,
            rel,
            x[..., 2:4] * flip,
            x[..., 8:10] * flip * 15,
            x[..., 4:6] * flip,
            q[..., 1:].abs(),
            rel.norm(dim=-1, keepdim=True),
        ),
        -1,
    )
    return features, flip


def anchor(x, name):
    f, flip = local(x, name)
    p = f[..., :2]
    if name == "corner":
        ahead = torch.full_like(p[..., 0], 0.15)
    else:
        aligned = (p[..., 1].abs() < 0.06) | (p[..., 0] > -0.19)
        ahead = torch.where(aligned, 0.45, -0.30)
    a = torch.stack((ahead, torch.zeros_like(ahead)), -1)
    return (p - a) * flip, flip


def guided(x, name, adjustment, released):
    delta, flip = anchor(x, name)
    chosen = delta - 0.15 * adjustment.tanh() * flip
    z = x[..., :11].clone()
    z[..., 4:6] = torch.where(released.unsqueeze(-1), x[..., 4:6], chosen)
    return z


def mlp(inp, out, hidden):
    return nn.Sequential(
        nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out)
    )


class Controller(nn.Module):
    def __init__(self, name, arm):
        super().__init__()
        self.name, self.arm = name, arm
        if arm in ("contact", "contact_bc", "distill") and name != "doorway":
            raise ValueError("The contact extension is for doorway only")
        self.high = arm in ("ours", "bc", "reinforce", "adaptive", "filtered", "contact", "contact_bc")
        self.central = arm == "mapush"
        self.nrobots = SIZE[name]
        self.base = weights("baseline")
        self.stride = STRIDE if self.high else 1
        self.dim = 4 * self.nrobots + 14 if self.central else 14
        self.pi = mlp(self.dim, 3 if self.high else 2, 128 if arm in ("dagger", "distill") else 64)
        if arm not in ("dagger", "distill"):
            nn.init.zeros_(self.pi[-1].weight)
            nn.init.zeros_(self.pi[-1].bias)
            if self.high:
                self.pi[-1].bias.data[2] = -3.0
        self.logstd = nn.Parameter(torch.full((2,), -1.7 if self.high else -2.1))
        self.v = mlp(14 * self.nrobots + self.nrobots + 1, 1, 96)

    def reset(self, b):
        self.release = torch.zeros((b.n, b.k), dtype=torch.long) if self.high else None
        if self.central:
            from experiments.handoff.planner import Reference

            self.path = Reference(b)

    def features(self, b):
        if self.central:
            self.ref, obs = self.path.features(b)
            return obs[:, None]
        return local(b.obs, self.name)[0]

    def decide(self, b, sample):
        x = self.features(b)
        out = self.pi(x)
        u = out[..., :2]
        if sample:
            u = u + torch.randn_like(u) * self.logstd.clamp(-3.0, -0.5).exp()
        if self.high:
            g = (torch.rand_like(out[..., 2]) < out[..., 2].sigmoid()) if sample else out[..., 2] > 0
            self.release[(self.release == 0) & g & ~b.stopped[:, None]] = b.t + 1
            u = torch.cat([u, g.float().unsqueeze(-1)], -1)
        self.command = u
        return x, out, u

    def drive(self, b):
        x = b.obs
        if self.arm in ("adaptive", "filtered", "contact", "contact_bc") and self.name == "doorway":
            from experiments.handoff.approach import tracking_action

            return tracking_action(
                x,
                self.base,
                self.release > 0,
                self.command[..., :2],
                contact=self.arm in ("contact", "contact_bc"),
            )
        if self.high:
            return actor(guided(x, self.name, self.command[..., :2], self.release > 0), self.base)
        if self.central:
            # One object goal for the team. Keep the shared frozen low-level policy.
            target = self.ref[:, None] + 0.25 * self.command.tanh()
            z = x[..., :11].clone()
            z[..., 4:6] = b.pkg.state.pos[:, None] - target
            return actor(z, self.base)
        if self.arm == "residual":
            prior = actor(routed(x, self.name), self.base)
            return (prior + 0.50 * self.command.tanh() * local(x, self.name)[1]).clamp(-1, 1)
        raise ValueError(self.arm)

    def act(self, b):
        if self.arm in ("dagger", "distill"):
            f, flip = local(b.obs, self.name)
            return self.pi(f).tanh() * flip
        if b.t % self.stride == 0:
            self.decide(b, False)
        return self.drive(b)


def restore(path, name, arm):
    d = torch.load(path, map_location="cpu", weights_only=True)
    assert d["arm"] == arm and d["env"] == name
    model = Controller(name, arm)
    model.load_state_dict(d["weights"])
    return model.eval()
