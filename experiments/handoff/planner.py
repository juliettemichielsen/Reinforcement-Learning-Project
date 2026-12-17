"""Centralized object path for the VMAS adaptation of Collaborative MAPush.

One goal-biased RRT per reset, in a continuous approximation to the post walls.
Only the centralized baseline gets this planner and the true team state.
"""

import torch


def swept_safe(a, z, door, wall, clearance):
    """Check the entire segment against the crate-inflated corridor boundaries."""
    x0, y0 = a.unbind(1)
    x1, y1 = z.unbind(1)
    lo, hi = torch.minimum(x0, x1), torch.maximum(x0, x1)
    dx = x1 - x0

    def at(x):
        t = ((x - x0) / torch.where(dx == 0, 1.0, dx)).clamp(0, 1)
        return y0 + t * (y1 - y0)

    if door:
        # Lateral extrema inside the wall slab occur at the clipped endpoints.
        peak = torch.maximum(at(-wall).abs(), at(wall).abs())
        peak = torch.where(dx == 0, torch.maximum(y0.abs(), y1.abs()), peak)
        return (hi < -wall) | (lo > wall) | (peak <= clearance)
    # The L is bounded below and to the right. Its missing upper-left
    # quadrant starts strictly to the left of the exit column.
    left_y = torch.where(x0 < x1, y0, y1)
    upper = torch.where(dx == 0, torch.maximum(y0, y1), torch.maximum(left_y, at(-wall)))
    return (hi <= wall) & (torch.minimum(y0, y1) >= -clearance) & (
        (lo >= -wall) | (upper <= clearance)
    )


def plan(b, *, audit=False, swept=False):
    s = b.scn
    flip = torch.stack([s.sx, s.sy], -1)
    source = (b.pkg.state.pos - b.knot) * flip
    goal = (b.pkg.goal.state.pos - b.knot) * flip
    n = b.n
    door = b.name == "doorway"
    halfx = s.package_length / 2
    halfy = s.package_width / 2
    if door:
        clearance = s.door_width / 2 - halfy
        target = goal
    else:
        room = s.exit_width / 2 - halfx
        clearance = s.width / 2 - halfy
        target = torch.stack([goal[:, 0].clamp(-room, room), goal[:, 1]], 1)

    def safe(a, z):
        if swept:
            wall = halfx + s.wall_thickness / 2 if door else room
            return swept_safe(a, z, door, wall, clearance)
        # Check synchronously in the two corridors, including segment endpoints.
        p = a[:, None] + (z - a)[:, None] * torch.linspace(0, 1, 17)[None, :, None]
        x, y = p.unbind(2)
        if door:
            ok = (x.abs() > halfx + 0.05) | (y.abs() <= clearance)
        else:
            ok = ((x <= room) & (y.abs() <= clearance)) | ((x.abs() <= room) & (y >= -clearance))
        return ok.all(1)

    gen = torch.Generator().manual_seed(int(b.hash[:8], 16))
    idx = torch.arange(n)
    nodes = source[:, None]
    parents = torch.zeros(n, 129, dtype=torch.long)
    last = torch.where(safe(source, target), 0, -1)
    for j in range(1, 129):
        if (last >= 0).all():
            break
        u = torch.rand(n, 3, generator=gen)
        q = torch.where(u[:, 2:] < 0.30, target, torch.where(u[:, 2:] < 0.60, 0.0, 2 * u[:, :2] - 1))
        i = (nodes - q[:, None]).square().sum(2).argmin(1)
        near = nodes[idx, i]
        d = q - near
        candidate = near + d * (0.22 / d.norm(dim=1, keepdim=True).clamp_min(0.22))
        new = torch.where(safe(near, candidate)[:, None], candidate, near)
        nodes = torch.cat([nodes, new[:, None]], 1)
        parents[:, j] = i
        last = torch.where((last < 0) & safe(new, target), j, last)
    # On exhaustion use the known corridor centreline as a fallback.
    if audit:
        return last
    fallback = int((last < 0).sum())
    chain = [target]
    ptr = last.clamp_min(0)
    while (ptr > 0).any():
        chain.append(nodes[idx, ptr])
        ptr = parents[idx, ptr]
    path = torch.stack([source, *reversed(chain)], 1)
    if fallback:
        if path.shape[1] < 4:
            path = torch.cat([source[:, None].expand(-1, 4 - path.shape[1], -1), path], 1)
        path[last < 0, 1:-1] = 0.0
        if door:
            path[last < 0, 1, 0] = -0.35
            path[last < 0, -2, 0] = 0.35
    length = (path[:, 1:] - path[:, :-1]).norm(dim=2)
    cum = torch.cat([torch.zeros(n, 1), length.cumsum(1)], 1)
    samples = torch.linspace(0, 1, 25)[None] * cum[:, -1:]
    i = torch.searchsorted(cum, samples, right=True).clamp(1, cum.size(1) - 1)
    I = idx[:, None]
    t = ((samples - cum[I, i - 1]) / length[I, i - 1].clamp_min(1e-7)).unsqueeze(-1)
    points = path[I, i - 1] + t * (path[I, i] - path[I, i - 1])
    return b.knot[:, None] + points * flip[:, None], fallback


class Reference:
    def __init__(self, b, *, swept=False):
        self.path, self.fallback = plan(b, swept=swept)
        self.idx = torch.arange(b.n)
        s = b.scn
        dims = (
            (s.door_width, s.package_length)
            if b.name == "doorway"
            else (s.exit_width, s.package_length)
        )
        self.sizes = torch.tensor(dims).expand(b.n, -1)
        self.cursor = torch.zeros(b.n, dtype=torch.long)

    def features(self, b):
        p = b.pkg.state.pos
        self.cursor = torch.maximum(self.cursor, (self.path - p[:, None]).square().sum(2).argmin(1))
        goal = b.pkg.goal.state.pos
        ref = torch.where(
            (self.cursor >= 19)[:, None], goal, self.path[self.idx, (self.cursor + 5).clamp_max(24)]
        )
        preview = self.path[self.idx, (self.cursor + 10).clamp_max(24)]
        x = torch.cat(
            [
                b.pos.flatten(1),
                b.vel.flatten(1),
                p,
                b.pkg.state.vel,
                goal,
                b.knot,
                ref,
                preview,
                self.sizes,
            ],
            1,
        )
        return ref, x
