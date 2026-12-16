"""CPU batch runner specialized to the two unrotated VMAS 1.5.2 crate scenarios.

Use Juliette's scenarios for seeded resets, fault schedules, event geometry and rooms.
Keep VMAS force/overlap kernels. Pack the static posts, skip pairs outside the broad
phase and accumulate in the order used by World.entities (posts before robots).
The default collector is unchanged. See tests/test_fast_mappo.py for parity checks.
"""

import torch
from tensordict import TensorDict
from vmas.simulator.physics import _get_closest_point_box, _get_inner_point_box
from vmas.simulator.utils import LINE_MIN_DIST

from transport.database import MAX_STEPS, make_env


class Batch:
    def __init__(self, row, n):
        self.name = name = row["env"]
        self.n = n
        if name not in ("corner", "doorway"):
            raise ValueError(name)
        self.env = make_env(row, num_envs=n, **{"obs_corner" if name == "corner" else "obs_door": True})
        self.obs = torch.stack(self.env.reset(), 1)
        self.scn = s = self.env.scenario
        self.pkg = p = s.packages[0]
        self.world = w = s.world
        self.robots = a = w.agents
        self.k = k = len(a)
        self.steps = MAX_STEPS[name]
        assert not p.rotatable and w._substeps == 1 and w._x_semidim == w._y_semidim
        assert not w._linear_friction and not w._gravity.any() and not p.shape.hollow
        assert w.entities == [p.goal, p, *s.walls, *a]
        assert all(q.mass == 1 and q.drag is None and q.max_speed is None for q in a)
        self.pos = torch.stack([q.state.pos for q in a], 1)
        self.vel = torch.stack([q.state.vel for q in a], 1)
        self.wall = torch.stack([q.state.pos for q in s.walls], 1)
        self.knot = s.corner_centre if name == "corner" else s.door_centre
        self.t = 0
        self.u_scale = a[0].action.u_multiplier_tensor
        self.radius = torch.tensor([q.shape.radius for q in [*s.walls, *a]])
        self.cutoff = torch.tensor(
            [q.shape.radius + p.shape.circumscribed_radius() for q in [*s.walls, *a]]
        )
        self.ij = torch.triu_indices(k, k, 1)
        self.post_contact = self.radius[:-k, None] + self.radius[-k:]
        self.robot_contact = self.radius[-k:][self.ij].sum(0)

    def _physics(self, u):
        w, pos, p = self.world, self.pos, self.pkg
        nw = self.wall.shape[1]
        # Sphere contacts. CPU index_add_ preserves wall and pair order for each body.
        dist = torch.cdist(self.wall, pos, compute_mode="donot_use_mm_for_euclid_dist")
        wall_idx, robot_idx = (dist <= self.post_contact).any(0).nonzero(as_tuple=True)
        i, j = self.ij
        close = ((pos[:, i] - pos[:, j]).norm(dim=-1) <= self.robot_contact).any(0)
        i, j = i[close], j[close]
        bodies = torch.cat((self.wall, pos), 1)
        left = torch.cat((wall_idx, i + nw))
        right = torch.cat((robot_idx, j))
        force = u
        if left.numel():
            f, neg = w._get_constraint_forces(
                bodies[:, left],
                pos[:, right],
                self.radius[left] + self.radius[nw + right],
                w._collision_force,
            )
            force.index_add_(1, right, neg)
            force.index_add_(1, i, f[:, wall_idx.numel() :])
        dists = (bodies - p.state.pos[:, None]).norm(dim=-1)
        inds = (dists <= self.cutoff).any(0).nonzero(as_tuple=True)[0]
        box_force = torch.zeros_like(p.state.pos)
        if inds.numel():
            ball = bodies[:, inds]
            box = p.state.pos[:, None].expand_as(ball)
            rot = p.state.rot[:, None].expand(-1, len(inds), -1)
            point = _get_closest_point_box(
                box,
                rot,
                torch.full(ball.shape[:-1], p.shape.width),
                torch.full(ball.shape[:-1], p.shape.length),
                ball,
            )
            inside, depth = _get_inner_point_box(ball, point, box)
            fs, fb = w._get_constraint_forces(
                ball, inside, self.radius[inds] + LINE_MIN_DIST + depth, w._collision_force
            )
            for z in fb.unbind(1):
                box_force += z
            keep = inds >= nw
            force[:, inds[keep] - nw] += fs[:, keep]
        dt = w._sub_dt
        self.vel = self.vel * (1 - w._drag) + force * dt
        self.pos = (pos + self.vel * dt).clamp(-w._x_semidim, w._x_semidim)
        p.state.vel = p.state.vel * (1 - w._drag) + (box_force / p.mass) * dt
        p.state.pos = (p.state.pos + p.state.vel * dt).clamp(-w._x_semidim, w._x_semidim)
        for agent, x, v in zip(self.robots, self.pos.unbind(1), self.vel.unbind(1)):
            agent.state.pos, agent.state.vel = x, v
        p.on_goal = w.is_overlapping(p, p.goal)

    def _observe(self):
        s, p = self.scn, self.pkg

        def shared(x):
            return x[:, None].expand(-1, self.k, -1)

        x = torch.cat(
            [
                self.pos,
                self.vel,
                shared(p.state.pos - p.goal.state.pos),
                p.state.pos[:, None] - self.pos,
                shared(p.state.vel),
                shared(p.on_goal.unsqueeze(-1)),
                self.knot[:, None] - self.pos,
            ],
            -1,
        )
        if s.state_noise:
            x += torch.stack([s._randn(q) for q in x.unbind(1)], 1) * s.state_noise
        return x

    def step(self, action):
        s = self.scn
        s._update_schedule()
        s.t += 1
        code = s.fault_type
        u = action * self.u_scale
        # Same per-agent random draw order as ScheduledFaults.process_action.
        if s.action_noise or (code == 2).any():
            for i, part in enumerate(u.unbind(1)):
                if s.action_noise:
                    part.add_(s._randn(part) * s.action_noise).clamp_(-1, 1)
                if (code[:, i] == 2).any():
                    r = torch.rand(part.shape, generator=s.rng) * 2 - 1
                    part.copy_(torch.where((code[:, i] == 2)[:, None], r, part))
        u.masked_fill_((code == 1).unsqueeze(-1), 0)
        if (code == 3).any():
            for i, a in enumerate(self.robots):
                if (code[:, i] == 3).any():
                    u[:, i] = torch.where((code[:, i] == 3)[:, None], s._opposing_force(a), u[:, i])
        u = torch.where((code == 4).unsqueeze(-1), u * 0.5, u)
        self._physics(u)
        self.t += 1
        self.obs = self._observe()


class Collector(Batch):
    """Use batched VMAS force kernels plus native resets on exactly the completed lanes."""

    def __init__(self, row, n):
        super().__init__(row, n)
        self.last_team = self.pkg.global_shaping.clone()
        self.last_dist = torch.stack([a.pkg_dist for a in self.robots], 1)

    def transition(self, action):
        self.step(action)
        s, p = self.scn, self.pkg
        team = s._crate_dist_left() * s.shaping_factor
        u = s._next_target() - p.state.pos
        u = u / (torch.linalg.vector_norm(u, dim=-1, keepdim=True) + 1e-6)
        target = p.state.pos - u * (max(s.package_length, s.package_width) / 2 + s.agent_radius + 0.02)
        distance = torch.linalg.vector_norm(self.pos - target[:, None], dim=-1)
        reward = (self.last_team - team).masked_fill(p.on_goal, 0.0)[:, None] + s.approach_shaping * (
            self.last_dist - distance
        )
        self.last_team, self.last_dist = team, distance
        goal = p.on_goal.clone()
        self.next_obs = self.obs
        if self.t != self.steps and goal.any():
            # Match TorchRL's reset_at semantics and random draws. Keep the other observations.
            if goal.all():
                self.env.reset(return_observations=False)
            else:
                for j in goal.nonzero().flatten().tolist():
                    self.env.reset_at(j, return_observations=False)
            self.pos = torch.stack([a.state.pos for a in self.robots], 1)
            self.vel = torch.stack([a.state.vel for a in self.robots], 1)
            self.last_team[goal] = p.global_shaping[goal]
            self.last_dist[goal] = torch.stack([a.pkg_dist for a in self.robots], 1)[goal]
            self.obs = self.obs.clone()
            self.obs[goal] = self._observe()[goal]
        return reward, goal


@torch.no_grad()
def collect(row, num_envs, policy):
    """Build the fields used by the database trainer, with time as the last batch dimension."""
    b = Collector(row, num_envs)
    obs, next_obs, actions, scores = [], [], [], []
    faulty, rewards, successes, returns = [], [], [], []
    running = torch.zeros(num_envs, b.k)
    for _ in range(b.steps):
        obs.append(b.obs)
        faulty.append(b.scn.faulty.clone())
        inputs = TensorDict({("agents", "observation"): b.obs}, batch_size=[num_envs])
        action, score = policy.get_dist(inputs).rsample_and_log_prob()
        actions.append(action)
        scores.append(score)
        reward, goal = b.transition(action)
        next_obs.append(b.next_obs)
        rewards.append(reward)
        successes.append(goal)
        running = running + reward
        returns.append(running)
        running = running.masked_fill(goal[:, None], 0.0)

    success = torch.stack(successes, 1)
    done = success.clone()
    # Only lanes without a reset have reached the VMAS horizon. Bootstrap the others.
    done[:, -1] |= ~success.any(1)
    return TensorDict(
        {
            ("agents", "observation"): torch.stack(obs, 1),
            ("agents", "action"): torch.stack(actions, 1),
            ("agents", "action_log_prob"): torch.stack(scores, 1),
            ("agents", "info", "faulty"): torch.stack(faulty, 1).float().unsqueeze(-1),
            ("next", "agents", "observation"): torch.stack(next_obs, 1),
            ("next", "agents", "reward"): torch.stack(rewards, 1).unsqueeze(-1),
            ("next", "agents", "episode_reward"): torch.stack(returns, 1).unsqueeze(-1),
            ("next", "agents", "info", "success"): success.float()[:, :, None, None].expand(
                -1, -1, b.k, 1
            ),
            ("next", "done"): done.unsqueeze(-1),
            ("next", "terminated"): done.unsqueeze(-1),
        },
        batch_size=[num_envs, b.steps],
    )
