"""Doorway scenario: push the crate through a gap in a wall to a goal on the other side.

Layout (mirror=False):

        y
        ^      wall at x = wall_x
        |          ||
        |          ||
        |  robots     door (gap of width door_width, centred at y = door_y)
        |  + crate        goal
        |          ||
        |          ||
        +--------------------------> x

- A wall runs across the arena at x = wall_x, made of a row of fixed round
  posts with a gap ("door") between them.
- Robots and crate start on the left of the wall, the goal on the right.
- mirror flips the layout:
    0 = as drawn above
    1 = top/bottom flip (door above the centre line moves below it)
    2 = left/right flip (robots and crate start on the RIGHT, goal on the left)
    3 = both flips
- Faults work exactly as in FaultyTransport (n_faulty, fault_mode, ...).
- obs_door=True appends the door centre relative to the robot (2 numbers) to
  each robot's observation. Default False keeps the original 11 inputs, so
  existing policies (e.g. runs/baseline) can be tested unchanged.

Scenario IDs make a mission reproducible, e.g. "door_w0.60_y0.30_m0_s3":
    w = door width, y = door centre, m = mirror (0-3), s = seed.
Use parse_scenario_id / scenario_id to convert, and make_doorway_env to build it.
"""
import re

import torch
from vmas.simulator.core import Landmark, Sphere
from vmas.simulator.utils import Color, ScenarioUtils

from transport.faulty_transport import FaultyTransport


class DoorwayTransport(FaultyTransport):
    def make_world(self, batch_dim, device, **kwargs):
        self.door_width = kwargs.pop("door_width", 0.6)
        self.door_y = kwargs.pop("door_y", 0.0)
        self.wall_x = kwargs.pop("wall_x", 0.0)
        self.wall_thickness = kwargs.pop("wall_thickness", 0.1)
        self.mirror = int(kwargs.pop("mirror", 0))
        if self.mirror not in (0, 1, 2, 3):
            raise ValueError("mirror must be 0, 1, 2 or 3")
        self.sx = -1.0 if self.mirror in (2, 3) else 1.0  # left/right flip
        self.sy = -1.0 if self.mirror in (1, 3) else 1.0  # top/bottom flip
        self.obs_door = kwargs.pop("obs_door", False)
        world = super().make_world(batch_dim, device, **kwargs)

        # The wall is a tight row of fixed round posts with a gap (the door).
        # (Box-against-box contact is unreliable in VMAS 1.5: the crate slid through a
        # solid Box wall. Box-against-round contact works, so posts it is.)
        half = self.world_semidim + 2 * self.agent_radius + max(self.package_length, self.package_width)
        self.y_lo, self.y_hi = -half, half
        dy = self.sy * self.door_y
        gap_lo, gap_hi = dy - self.door_width / 2, dy + self.door_width / 2
        if gap_lo <= self.y_lo or gap_hi >= self.y_hi:
            raise ValueError("Door does not fit inside the arena")
        self.door_centre = (self.sx * self.wall_x, dy)
        r = self.wall_thickness / 2
        step = r * 1.2  # posts overlap, so nothing slips between them
        ys = []
        y = gap_lo - r          # door edge = post surface
        while y > self.y_lo - r:
            ys.append(y); y -= step
        y = gap_hi + r
        while y < self.y_hi + r:
            ys.append(y); y += step
        self.walls = []
        for i, y in enumerate(ys):
            post = Landmark(name=f"wall_{i}", collide=True, movable=False,
                            shape=Sphere(radius=r), color=Color.BLACK)
            post.centre_y = y
            self.walls.append(post)
            world.add_landmark(post)
        return world

    # ---------- layout ----------
    def _place(self, entities, env_index, x_bounds, y_bounds, min_dist, occupied=None):
        ScenarioUtils.spawn_entities_randomly(
            entities, self.world, env_index, min_dist_between_entities=min_dist,
            x_bounds=x_bounds, y_bounds=y_bounds, occupied_positions=occupied)

    def reset_world_at(self, env_index=None):
        # Parent reset: random positions, fault sampling, shaping state. We then
        # move everything into the doorway layout and recompute the shaping state.
        super().reset_world_at(env_index)
        dev = self.world.device
        for wall in self.walls:
            pos = torch.tensor([self.door_centre[0], wall.centre_y], device=dev, dtype=torch.float32)
            if env_index is None:
                wall.set_pos(pos.expand(self.world.batch_dim, 2), batch_index=None)
            else:
                wall.set_pos(pos, batch_index=env_index)

        pkg = self.packages[0]
        goal = pkg.goal
        crate_half = max(self.package_length, self.package_width) / 2
        margin = self.wall_thickness / 2 + crate_half + 0.1
        semi = self.world_semidim
        # robots: left side, away from the wall
        self._place(self.world.agents, env_index,
                    (-semi, self.wall_x - margin), (-semi * 0.9, semi * 0.9),
                    self.agent_radius * 2)
        occ = torch.stack([a.state.pos for a in self.world.agents], dim=1)
        if env_index is not None:
            occ = occ[env_index].unsqueeze(0)
        # crate: left side, between the robots' area and the wall
        self._place([pkg], env_index,
                    (-semi + 0.4, self.wall_x - margin), (-semi * 0.7, semi * 0.7),
                    pkg.shape.circumscribed_radius() + self.agent_radius + 0.01, occupied=occ)
        # goal: right side
        self._place([goal], env_index,
                    (self.wall_x + margin, semi - 0.1), (-semi * 0.7, semi * 0.7), 0.0)
        if self.mirror:
            # positions above were drawn in the un-flipped layout (door at +door_y);
            # flip them into this layout
            flip = torch.tensor([self.sx, self.sy], device=dev)
            for e in [*self.world.agents, pkg, goal]:
                p = e.state.pos * flip
                e.set_pos(p if env_index is None else p[env_index], batch_index=env_index)

        # recompute what the parent computed from the old positions
        pkg.on_goal = self.world.is_overlapping(pkg, goal)
        d = torch.linalg.vector_norm(pkg.state.pos - goal.state.pos, dim=-1) * self.shaping_factor
        if env_index is None:
            pkg.global_shaping = d
        else:
            pkg.global_shaping[env_index] = d[env_index]
        for a in self.world.agents:
            dist = self._agent_pkg_dist(a)
            if env_index is None:
                a.pkg_dist = dist.clone()
            else:
                a.pkg_dist[env_index] = dist[env_index]

    # ---------- observation ----------
    def observation(self, agent):
        obs = super().observation(agent)
        if self.obs_door:
            door = torch.tensor(self.door_centre, device=self.world.device, dtype=torch.float32)
            obs = torch.cat([obs, door - agent.state.pos], dim=-1)
        return obs

    # ---------- helpers ----------
    def crate_through_door(self):
        """True once the crate's centre has crossed the wall line."""
        return (self.packages[0].state.pos[:, 0] - self.door_centre[0]) * self.sx > 0


# ---------- scenario IDs ----------
ID_RE = re.compile(r"^door_w(?P<w>[\d.]+)_y(?P<y>-?[\d.]+)_m(?P<m>[0-3])_s(?P<s>\d+)$")


def scenario_id(door_width, door_y=0.0, mirror=False, seed=0):
    return f"door_w{door_width:.2f}_y{door_y:.2f}_m{int(mirror)}_s{seed}"


def parse_scenario_id(sid):
    m = ID_RE.match(sid)
    if not m:
        raise ValueError(f"Not a doorway scenario ID: {sid}")
    return dict(door_width=float(m["w"]), door_y=float(m["y"]), mirror=int(m["m"])), int(m["s"])


def make_doorway_env(sid, num_envs=1, device="cpu", max_steps=300, n_agents=4,
                     package_mass=10.0, torchrl=True, **fault_kwargs):
    """Build the mission described by a scenario ID.

    torchrl=True returns a TorchRL VmasEnv (what transport.train policies use);
    False returns a plain vmas environment (handy for scripted controllers).
    Fault options (n_faulty, fault_mode, p_fault, obs_faults, ...) pass through.
    """
    geom, seed = parse_scenario_id(sid)
    kw = dict(n_agents=n_agents, package_mass=package_mass, **geom)
    kw.setdefault("p_fault", 0.0)
    kw.update(fault_kwargs)
    if torchrl:
        from torchrl.envs.libs.vmas import VmasEnv
        return VmasEnv(scenario=DoorwayTransport(), num_envs=num_envs, continuous_actions=True,
                       max_steps=max_steps, device=device, seed=seed, **kw)
    import vmas
    return vmas.make_env(scenario=DoorwayTransport(), num_envs=num_envs, device=device,
                         continuous_actions=True, max_steps=max_steps, seed=seed, **kw)
