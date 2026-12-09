"""Corner scenario: push the crate along an L-shaped corridor and around a 90-degree turn.

Layout (mirror=0), corner centre at (corner_x, corner_y):

        y
        ^            |   |   <- exit leg (width exit_width), goal up here
        |            |   |
        |  ----------+   |
        |  robots  crate     <- entry leg (width width)
        |  --------------+
        +---------------------------> x

- Walls are rows of fixed round posts (same trick as the doorway: box-against-box
  contact is unreliable in VMAS 1.5, box-against-round works).
- The arena edge closes the far ends of both legs.
- Robots start at the far end of the entry leg, the crate between them and the turn,
  the goal in the exit leg just past the turn.
- mirror flips the layout (same codes as the doorway):
    -1 = each episode picks one of 0-3 at random (for training)
    0 = start on the left, travel right, turn up    (left turn)
    1 = top/bottom flip: turn down                  (right turn)
    2 = left/right flip: start on the right, turn up (right turn)
    3 = both flips                                   (left turn)
- Difficulty knobs: width (entry leg), exit_width (space to turn into), crate_length
  (a long crate has to rotate in the turn). exit_width < crate width is impossible
  (negative check).
- Faults work exactly as in FaultyTransport (n_faulty, fault_mode, ...).
- obs_corner=True appends the corner centre relative to the robot (2 numbers).
  Default False keeps the original 11 inputs, so open-floor policies run unchanged.
- path_reward=True measures the crate's progress along the corridor
  (crate -> corner -> goal) instead of in a straight line through the wall.

Scenario IDs make a mission reproducible, e.g. "corner_w0.70_e0.70_l0.30_m1_s3":
    w = entry width, e = exit width, l = crate length, m = mirror (0-3), s = seed.
"""
import re

import torch
from vmas.simulator.core import Landmark, Sphere
from vmas.simulator.utils import Color, ScenarioUtils

from transport.faulty_transport import FaultyTransport


class CornerTransport(FaultyTransport):
    def make_world(self, batch_dim, device, **kwargs):
        self.width = kwargs.pop("width", 0.7)
        self.exit_width = kwargs.pop("exit_width", None) or self.width
        self.corner_x = kwargs.pop("corner_x", 0.6)
        self.corner_y = kwargs.pop("corner_y", -0.6)
        self.wall_thickness = kwargs.pop("wall_thickness", 0.1)
        # how far the crate starts before the turn, and the goal after it, beyond the minimum
        self.start_gap = kwargs.pop("start_gap", (0.05, 0.3))
        self.goal_gap = kwargs.pop("goal_gap", (0.4, 0.7))
        if "crate_length" in kwargs:
            kwargs["package_length"] = kwargs.pop("crate_length")
        self.mirror = int(kwargs.pop("mirror", 0))
        if self.mirror not in (-1, 0, 1, 2, 3):
            raise ValueError("mirror must be -1 (random), 0, 1, 2 or 3")
        self.obs_corner = kwargs.pop("obs_corner", False)
        self.path_reward = kwargs.pop("path_reward", True)
        world = super().make_world(batch_dim, device, **kwargs)

        if self.width <= self.package_width:
            raise ValueError("The entry leg must be wider than the crate (crate width "
                             f"{self.package_width}); use exit_width for impossible cases")
        half = self.world_semidim + 2 * self.agent_radius + max(self.package_length, self.package_width)
        self.y_lo, self.y_hi = -half, half
        r = self.wall_thickness / 2
        xc, yc, w1, w2 = self.corner_x, self.corner_y, self.width, self.exit_width
        if xc + w2 / 2 + r >= half or yc - w1 / 2 - r <= -half:
            raise ValueError("Corner does not fit inside the arena")
        segments = [
            ((-half, yc - w1 / 2 - r), (xc + w2 / 2 + r, yc - w1 / 2 - r)),  # outer wall of entry leg
            ((xc + w2 / 2 + r, yc - w1 / 2 - r), (xc + w2 / 2 + r, half)),  # outer wall of exit leg
            ((-half, yc + w1 / 2 + r), (xc - w2 / 2 - r, yc + w1 / 2 + r)),  # inner wall of entry leg
            ((xc - w2 / 2 - r, yc + w1 / 2 + r), (xc - w2 / 2 - r, half)),   # inner wall of exit leg
        ]
        points = []
        for (x0, y0), (x1, y1) in segments:
            length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            n = int(length / (r * 1.2)) + 1  # posts overlap, so nothing slips between them
            for k in range(n + 1):
                points.append((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n))
        self.walls = []
        for i, (x, y) in enumerate(points):
            post = Landmark(name=f"wall_{i}", collide=True, movable=False,
                            shape=Sphere(radius=r), color=Color.BLACK)
            post.base_pos = (x, y)
            self.walls.append(post)
            world.add_landmark(post)
        # per-episode flips: +1 = not flipped, -1 = flipped
        self.sx = torch.ones(batch_dim, device=device)
        self.sy = torch.ones(batch_dim, device=device)
        return world

    @property
    def corner_centre(self):
        """Corner centre per episode, shape (batch, 2)."""
        return torch.stack([self.sx * self.corner_x, self.sy * self.corner_y], dim=-1)

    # ---------- layout ----------
    def _pick_mirror(self, env_index):
        dev = self.world.device
        n = self.world.batch_dim if env_index is None else 1
        if self.mirror == -1:
            m = torch.randint(0, 4, (n,), device=dev)
        else:
            m = torch.full((n,), self.mirror, device=dev)
        sx = torch.where((m == 2) | (m == 3), -1.0, 1.0)
        sy = torch.where((m == 1) | (m == 3), -1.0, 1.0)
        if env_index is None:
            self.sx[:], self.sy[:] = sx, sy
        else:
            self.sx[env_index], self.sy[env_index] = sx[0], sy[0]

    def reset_world_at(self, env_index=None):
        # Parent reset: random positions, fault sampling, shaping state. We then move
        # everything into the corridor and recompute the shaping state.
        super().reset_world_at(env_index)
        self._pick_mirror(env_index)
        flip = torch.stack([self.sx, self.sy], dim=-1)
        dev = self.world.device
        for wall in self.walls:
            pos = torch.tensor(wall.base_pos, device=dev, dtype=torch.float32) * flip
            wall.set_pos(pos if env_index is None else pos[env_index], batch_index=env_index)

        pkg, goal = self.packages[0], self.packages[0].goal
        xc, yc, w1, w2 = self.corner_x, self.corner_y, self.width, self.exit_width
        hx, hy, ra = self.package_length / 2, self.package_width / 2, self.agent_radius
        # positions are drawn in the un-flipped layout, then flipped
        d_lo = w2 / 2 + hx + self.start_gap[0]
        d_hi = w2 / 2 + hx + self.start_gap[1]
        crate_x = (xc - d_hi, xc - d_lo)
        slack = max(w1 / 2 - hy - 0.02, 0.0)
        ScenarioUtils.spawn_entities_randomly(
            [pkg], self.world, env_index, min_dist_between_entities=0.0,
            x_bounds=crate_x, y_bounds=(yc - slack, yc + slack))
        # robots: behind the furthest possible crate position, inside the entry leg
        robot_x = (crate_x[0] - hx - 0.3, crate_x[0] - hx - 0.06)
        robot_y = (yc - w1 / 2 + ra + 0.02, yc + w1 / 2 - ra - 0.02)
        ScenarioUtils.spawn_entities_randomly(
            self.world.agents, self.world, env_index, min_dist_between_entities=ra * 2.2,
            x_bounds=robot_x, y_bounds=robot_y)
        jitter = max(w2 / 2 - 0.2, 0.0)
        ScenarioUtils.spawn_entities_randomly(
            [goal], self.world, env_index, min_dist_between_entities=0.0,
            x_bounds=(xc - jitter, xc + jitter),
            y_bounds=(yc + w1 / 2 + self.goal_gap[0], yc + w1 / 2 + self.goal_gap[1]))
        for e in [*self.world.agents, pkg, goal]:
            p = e.state.pos * flip
            e.set_pos(p if env_index is None else p[env_index], batch_index=env_index)
            e.set_rot(torch.zeros_like(e.state.rot) if env_index is None
                      else torch.zeros_like(e.state.rot[env_index]), batch_index=env_index)

        # recompute what the parent computed from the old positions
        pkg.on_goal = self.world.is_overlapping(pkg, goal)
        d = self._crate_dist_left() * self.shaping_factor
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

    # ---------- progress along the corridor ----------
    def _local(self, pos):
        """Position in the un-flipped layout (so one set of rules covers all mirrors)."""
        return pos * torch.stack([self.sx, self.sy], dim=-1)

    def _before_turn(self):
        """True while the crate centre has not yet reached the exit leg's column."""
        x = self._local(self.packages[0].state.pos)[:, 0]
        return x < self.corner_x - (self.exit_width / 2 - self.package_width / 2)

    def _next_target(self):
        pkg = self.packages[0]
        if not self.path_reward:
            return pkg.goal.state.pos
        return torch.where(self._before_turn().unsqueeze(-1), self.corner_centre, pkg.goal.state.pos)

    def _crate_dist_left(self):
        pkg = self.packages[0]
        direct = torch.linalg.vector_norm(pkg.state.pos - pkg.goal.state.pos, dim=-1)
        if not self.path_reward:
            return direct
        c = self.corner_centre
        via = (torch.linalg.vector_norm(pkg.state.pos - c, dim=-1)
               + torch.linalg.vector_norm(c - pkg.goal.state.pos, dim=-1))
        return torch.where(self._before_turn(), via, direct)

    def _agent_pkg_dist(self, agent):
        """Distance from the robot to the push spot behind the crate, on the side facing
        away from the crate's next target (corner, then goal)."""
        pkg = self.packages[0]
        to_t = self._next_target() - pkg.state.pos
        to_t = to_t / (torch.linalg.vector_norm(to_t, dim=-1, keepdim=True) + 1e-6)
        offset = max(self.package_length, self.package_width) / 2 + self.agent_radius + 0.02
        spot = pkg.state.pos - to_t * offset
        return torch.linalg.vector_norm(agent.state.pos - spot, dim=-1)

    def reward(self, agent):
        # Same as the doorway: Transport + FaultyTransport rewards, with the crate's
        # distance measured along the corridor.
        pkg = self.packages[0]
        if agent is self.world.agents[0]:
            self.rew = torch.zeros(self.world.batch_dim, device=self.world.device)
            pkg.on_goal = self.world.is_overlapping(pkg, pkg.goal)
            pkg.color = torch.tensor(Color.RED.value, device=self.world.device,
                                     dtype=torch.float32).repeat(self.world.batch_dim, 1)
            pkg.color[pkg.on_goal] = torch.tensor(Color.GREEN.value, device=self.world.device,
                                                  dtype=torch.float32)
            shaping = self._crate_dist_left() * self.shaping_factor
            moving = ~pkg.on_goal
            self.rew[moving] += pkg.global_shaping[moving] - shaping[moving]
            pkg.global_shaping = shaping
        d = self._agent_pkg_dist(agent)
        own = self.approach_shaping * (agent.pkg_dist - d)
        agent.pkg_dist = d
        return self.rew + own

    # ---------- observation ----------
    def observation(self, agent):
        obs = super().observation(agent)
        if self.obs_corner:
            obs = torch.cat([obs, self.corner_centre - agent.state.pos], dim=-1)
        return obs

    # ---------- helpers ----------
    def crate_turned(self):
        """True once the whole crate (its centre, by more than half a crate) is in the exit leg."""
        y = self._local(self.packages[0].state.pos)[:, 1]
        reach = max(self.package_length, self.package_width) / 2
        return y > self.corner_y + self.width / 2 + reach


# ---------- scenario IDs ----------
ID_RE = re.compile(r"^corner_w(?P<w>[\d.]+)_e(?P<e>[\d.]+)_l(?P<l>[\d.]+)_m(?P<m>[0-3])_s(?P<s>\d+)$")


def scenario_id(width, exit_width=None, crate_length=0.3, mirror=0, seed=0):
    exit_width = width if exit_width is None else exit_width
    return f"corner_w{width:.2f}_e{exit_width:.2f}_l{crate_length:.2f}_m{int(mirror)}_s{seed}"


def parse_scenario_id(sid):
    m = ID_RE.match(sid)
    if not m:
        raise ValueError(f"Not a corner scenario ID: {sid}")
    return dict(width=float(m["w"]), exit_width=float(m["e"]), crate_length=float(m["l"]),
                mirror=int(m["m"])), int(m["s"])


def make_corner_env(sid, num_envs=1, device="cpu", max_steps=500, n_agents=4,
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
        return VmasEnv(scenario=CornerTransport(), num_envs=num_envs, continuous_actions=True,
                       max_steps=max_steps, device=device, seed=seed, **kw)
    import vmas
    return vmas.make_env(scenario=CornerTransport(), num_envs=num_envs, device=device,
                         continuous_actions=True, max_steps=max_steps, seed=seed, **kw)
