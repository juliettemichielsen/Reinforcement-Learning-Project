"""VMAS Transport scenario with injected robot faults.

At reset, the scenario chooses which robots have their commands overridden
for the episode. A frozen drive commands zero force and the robot can still
move through contact. The other overrides apply random forces or drive the
robot to the goal side of the package to push it away from the goal.

Scenario kwargs (pass to vmas.make_env / VmasEnv):
    p_fault       probability each robot is faulty in an episode (default 0.25)
    n_faulty      if set (int), exactly this many random robots are faulty;
                  overrides p_fault (used for evaluation curves)
    fault_mode    "random" | "frozen" | "adversarial" | "balanced" (default "random")
                  Balanced episodes draw uniformly among a clean team and a
                  single frozen, random, or adversarial robot. The affected
                  robot is uniform across the team. This setting ignores
                  p_fault and max_faulty and is incompatible with n_faulty.
    obs_faults    if True, every robot also observes the fault flags of the
                  whole team (the "oracle knows who is broken" variant)
    max_faulty    cap on faulty robots per episode when using p_fault
                  (default n_agents - 1, so at least one robot works)
    approach_shaping  per-robot reward for getting closer to the push spot
                  behind the package (side facing away from the goal)
                  (default 10; set 0 to disable). Without it MAPPO barely learns.
Plus the usual Transport kwargs: n_agents, package_mass, package_width, ...

Per-robot info includes the active fault_mode as a scalar (0 healthy,
1 frozen, 2 random, 3 adversarial).

Defaults differ from stock VMAS Transport: package_mass=10 and a 0.3 x 0.3
package (stock: mass 50, 0.15 x 0.15). With stock values 4 robots move the
package only ~0.17 units per 100 steps and only 2 robots fit on one side, so
episodes almost never succeed. With these values push speed grows with the
number of pushing robots (~0.21 / 0.39 / 0.54 / 0.66 units per 100 steps for
1/2/3/4 pushers), so losing robots measurably slows the team down.
"""
import torch
import vmas
from vmas.scenarios.transport import Scenario as Transport


FAULT_CODES = {"frozen": 1, "random": 2, "adversarial": 3}


class FaultyTransport(Transport):
    def make_world(self, batch_dim, device, **kwargs):
        self.p_fault = kwargs.pop("p_fault", 0.25)
        self.episode_fault_prob = kwargs.pop("episode_fault_prob", None)
        if self.episode_fault_prob is not None:
            if not 0 <= self.episode_fault_prob <= 1:
                raise ValueError("episode_fault_prob must be in [0, 1]")
        self.n_faulty = kwargs.pop("n_faulty", None)
        self.fault_mode = kwargs.pop("fault_mode", "random")
        self.obs_faults = kwargs.pop("obs_faults", False)
        n_agents = kwargs.get("n_agents", 4)
        self.max_faulty = kwargs.pop("max_faulty", n_agents - 1)
        self.approach_shaping = kwargs.pop("approach_shaping", 10.0)
        kwargs.setdefault("package_mass", 10)
        kwargs.setdefault("package_width", 0.3)
        kwargs.setdefault("package_length", 0.3)
        if self.fault_mode not in (*FAULT_CODES, "balanced"):
            raise ValueError(f"Unknown fault mode: {self.fault_mode}")
        if self.fault_mode == "balanced" and self.n_faulty is not None:
            raise ValueError("Balanced episodes choose their own fault count; omit n_faulty.")
        world = super().make_world(batch_dim, device, **kwargs)
        self.faulty = torch.zeros(batch_dim, n_agents, dtype=torch.bool, device=device)
        self.episode_fault_mode = torch.full(
            (batch_dim,), FAULT_CODES.get(self.fault_mode, 0), dtype=torch.long, device=device
        )
        return world

    # ---------- fault sampling ----------
    def _sample_faults(self, n_envs):
        n = len(self.world.agents)
        dev = self.world.device
        if self.n_faulty is not None:
            # exactly k faulty robots, chosen uniformly at random
            scores = torch.rand(n_envs, n, device=dev)
            idx = scores.argsort(dim=1)[:, : self.n_faulty]
            mask = torch.zeros(n_envs, n, dtype=torch.bool, device=dev)
            mask.scatter_(1, idx, True)
            return mask
        mask = torch.rand(n_envs, n, device=dev) < self.p_fault
        # cap the number of faulty robots: drop extra faults at random
        while True:
            too_many = mask.sum(1) > self.max_faulty
            if not too_many.any():
                return mask
            scores = torch.rand(n_envs, n, device=dev) * mask
            drop = scores.argmax(dim=1)
            mask[too_many, drop[too_many]] = False

    def _agent_pkg_dist(self, agent):
        """Distance from the robot to the 'push spot': just behind the package,
        on the side facing away from the goal. Rewarding approach to this spot
        (rather than to the package centre) stops robots from ramming the
        package from the goal side and pushing it away."""
        pkg = self.packages[0]
        to_goal = pkg.goal.state.pos - pkg.state.pos
        to_goal = to_goal / (torch.linalg.vector_norm(to_goal, dim=-1, keepdim=True) + 1e-6)
        offset = max(self.package_length, self.package_width) / 2 + self.agent_radius + 0.02
        spot = pkg.state.pos - to_goal * offset
        return torch.linalg.vector_norm(agent.state.pos - spot, dim=-1)

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        for a in self.world.agents:
            d = self._agent_pkg_dist(a)
            if env_index is None or not hasattr(a, "pkg_dist"):
                a.pkg_dist = d.clone()
            else:
                a.pkg_dist[env_index] = d[env_index]
        rows = slice(None) if env_index is None else [env_index]
        count = self.world.batch_dim if env_index is None else 1
        if self.fault_mode == "balanced":
            device = self.world.device
            if self.episode_fault_prob is None:
                modes = torch.randint(4, (count,), device=device)
            else:
                has_fault = (
                    torch.rand(count, device=device)
                    < self.episode_fault_prob
                )
                modes = torch.randint(1, 4, (count,), device=device)
                modes = torch.where(
                    has_fault, modes, torch.zeros_like(modes)
                )
            victims = torch.randint(len(self.world.agents), (count, 1), device=device)
            mask = torch.zeros(count, len(self.world.agents), dtype=torch.bool, device=device)
            mask.scatter_(1, victims, modes.ne(0).unsqueeze(1))
            self.episode_fault_mode[rows] = modes
            self.faulty[rows] = mask
        else:
            self.faulty[rows] = self._sample_faults(count)

    # ---------- fault behaviour (runs every step, after the policy acts) ----------
    def _opposing_force(self, agent):
        pkg = self.packages[0]
        away = pkg.state.pos - pkg.goal.state.pos
        away = away / (away.norm(dim=-1, keepdim=True) + 1e-6)
        target = pkg.state.pos - away * 0.12
        to_target = target - agent.state.pos
        d = to_target.norm(dim=-1, keepdim=True)
        direction = torch.where(d > 0.05, to_target / (d + 1e-6), away)
        return direction * agent.action.u_range_tensor

    def process_action(self, agent):
        i = self.world.agents.index(agent)
        m = self.faulty[:, i].unsqueeze(-1)
        u = agent.action.u
        if self.fault_mode in ("random", "balanced"):
            bad = (torch.rand_like(u) * 2 - 1) * agent.action.u_range_tensor
            if self.fault_mode == "balanced":
                modes = self.episode_fault_mode.unsqueeze(-1)
                bad = torch.where(modes == FAULT_CODES["random"], bad, torch.zeros_like(u))
                bad = torch.where(modes == FAULT_CODES["adversarial"], self._opposing_force(agent), bad)
        elif self.fault_mode == "frozen":
            bad = torch.zeros_like(u)
        else:
            bad = self._opposing_force(agent)
        agent.action.u = torch.where(m, bad, u)

    # ---------- reward ----------
    def reward(self, agent):
        shared = super().reward(agent)            # package-progress reward (team)
        d = self._agent_pkg_dist(agent)
        # potential-based shaping for approaching the push spot behind the
        # package; stops mattering once the robot is in position
        own = self.approach_shaping * (agent.pkg_dist - d)
        agent.pkg_dist = d
        return shared + own

    # ---------- observation / info ----------
    def observation(self, agent):
        obs = super().observation(agent)
        if self.obs_faults:
            obs = torch.cat([obs, self.faulty.float()], dim=-1)
        return obs

    def info(self, agent):
        i = self.world.agents.index(agent)
        on_goal = torch.stack([p.on_goal for p in self.packages], dim=1).all(-1)
        return {
            "faulty": self.faulty[:, i].float(),
            "fault_mode": (self.episode_fault_mode * self.faulty[:, i]).float(),
            "success": on_goal.float(),
        }


if __name__ == "__main__":
    # quick smoke test
    env = vmas.make_env(scenario=FaultyTransport(), num_envs=8, device="cpu",
                        continuous_actions=True, n_agents=4, p_fault=0.25)
    env.reset()
    for _ in range(20):
        obs, rews, dones, info = env.step([env.get_random_action(a) for a in env.agents])
    print(env.scenario.faulty.int())
    print("ok")
