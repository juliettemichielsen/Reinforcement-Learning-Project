"""Exact fault schedules and noise, for the open floor, the doorway and the corner.

The normal environments (FaultyTransport and its children) draw random broken robots at
the start of each episode. For the scenario database we need the opposite: say exactly
which robot breaks, how, when and for how long, so a mission can be rebuilt and replayed.

Scenario kwargs (on top of each environment's own settings):
    fault_schedule  list of faults (at most 2), each a dict or a string "type|robot|start|duration":
        type      frozen | random | adversarial | partial
                  (partial = the robot's drive works at half power)
        robot     0..n-1      a fixed robot
                  closest     the healthy robot closest to the crate when the fault starts
                  farthest    the healthy robot farthest from the crate (control: a bystander)
        start     step:N      at step N (step:0 = broken from the start)
                  contact     when any robot first touches the crate
                  progress:F  when the crate has covered fraction F of its route
                  door_near / door_entry / door_straddle      (doorway only)
                      crate 0.2 before the wall / crate front edge at the wall / crate centre in the door
                  turn_entry / turn_start / turn_mid          (corner only)
                      crate front edge reaches the turn / crate centre in the turn / crate halfway round
                  (the corner crate starts close to the turn, so there is no "turn_near";
                   use contact or progress:F for faults before the maneuver)
        duration  perm (until the end) or a number of steps
    action_noise    random noise on every robot's push, as a fraction of the maximum force
                    (Gaussian, standard deviation; 0 = none)
    state_noise     random noise on everything a robot observes, in arena units
                    (Gaussian, standard deviation; 0 = none)
    noise_seed      seed of the noise (and of random-fault forces). These use their own random
                    generator, so turning noise or faults on never changes the starting positions.

Each step the environment records, per episode, when each fault actually started
(trigger_step, -1 = never) and which robot it hit (fault_robot, -1 = none yet).
scn.faulty always shows which robots are broken right now, so obs_faults and info work as before.
"""
import torch

from transport.corner import CornerTransport
from transport.doorway import DoorwayTransport
from transport.faulty_transport import FaultyTransport

FAULT_TYPES = ("frozen", "random", "adversarial", "partial")
COMMON_EVENTS = ("contact",)
ENV_EVENTS = {
    "open": (),
    "doorway": ("door_near", "door_entry", "door_straddle"),
    "corner": ("turn_entry", "turn_start", "turn_mid"),
}
NEAR = 0.2  # door_near: the crate is this far from the wall
PARTIAL_POWER = 0.5


def parse_fault(f):
    """'frozen|closest|turn_mid|perm' or a dict -> dict(type, robot, start, duration)."""
    if isinstance(f, dict):
        d = dict(f)
    else:
        parts = [p.strip() for p in str(f).split("|")]
        if len(parts) != 4:
            raise ValueError(f"A fault needs 4 parts type|robot|start|duration, got: {f}")
        d = dict(zip(("type", "robot", "start", "duration"), parts))
    if d["type"] not in FAULT_TYPES:
        raise ValueError(f"Unknown fault type {d['type']} (use one of {FAULT_TYPES})")
    r = d["robot"]
    d["robot"] = int(r) if str(r).lstrip("-").isdigit() else str(r)
    if isinstance(d["robot"], str) and d["robot"] not in ("closest", "farthest"):
        raise ValueError(f"robot must be a number, 'closest' or 'farthest', got {r}")
    dur = d.get("duration", "perm")
    d["duration"] = None if dur in (None, "perm", "", 0, "0") else int(dur)
    d["start"] = str(d["start"])
    return d


def fault_to_str(d):
    dur = "perm" if d["duration"] is None else str(d["duration"])
    return f"{d['type']}|{d['robot']}|{d['start']}|{dur}"


def check_start(start, env):
    if start.startswith("step:"):
        if int(start[5:]) < 0:
            raise ValueError("step must be >= 0")
        return
    if start.startswith("progress:"):
        if not 0 < float(start[9:]) < 1:
            raise ValueError("progress must be between 0 and 1")
        return
    if start in COMMON_EVENTS or start in ENV_EVENTS[env]:
        return
    raise ValueError(f"Start '{start}' is not valid for env '{env}' "
                     f"(use step:N, progress:F, {', '.join(COMMON_EVENTS + ENV_EVENTS[env])})")


class ScheduledFaults:
    """Mixin: put it before an environment class (see the three classes at the bottom)."""
    ENV = None

    def make_world(self, batch_dim, device, **kwargs):
        schedule = kwargs.pop("fault_schedule", None) or []
        if isinstance(schedule, str):
            schedule = [s for s in schedule.split(";") if s.strip() and s.strip() != "healthy"]
        self.schedule = [parse_fault(f) for f in schedule]
        if len(self.schedule) > 2:
            raise ValueError("At most 2 faults per mission")
        self.action_noise = float(kwargs.pop("action_noise", 0.0))
        self.state_noise = float(kwargs.pop("state_noise", 0.0))
        noise_seed = int(kwargs.pop("noise_seed", 0))
        for name in ("n_faulty", "fault_mode", "max_faulty"):
            kwargs.pop(name, None)
        kwargs["p_fault"] = 0.0  # no random faults: the schedule decides
        world = super().make_world(batch_dim, device, **kwargs)
        n = len(world.agents)
        for f in self.schedule:
            check_start(f["start"], self.ENV)
            if isinstance(f["robot"], int) and not 0 <= f["robot"] < n:
                raise ValueError(f"robot {f['robot']} does not exist in a team of {n}")
        nf = max(len(self.schedule), 1)
        self.t = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.trigger_step = torch.full((batch_dim, nf), -1, dtype=torch.long, device=device)
        self.fault_robot = torch.full((batch_dim, nf), -1, dtype=torch.long, device=device)
        self.start_dist = torch.ones(batch_dim, device=device)
        self.fault_type = torch.zeros(batch_dim, n, dtype=torch.long, device=device)  # 0 = healthy
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(noise_seed)
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        rows = slice(None) if env_index is None else env_index
        self.t[rows] = 0
        self.trigger_step[rows] = -1
        self.fault_robot[rows] = -1
        self.faulty[rows] = False
        self.fault_type[rows] = 0
        self.start_dist[rows] = self._dist_left()[rows].clamp_min(1e-6)

    # ---------- where is the crate on its route ----------
    def _dist_left(self):
        if hasattr(self, "_crate_dist_left"):
            return self._crate_dist_left()
        pkg = self.packages[0]
        return torch.linalg.vector_norm(pkg.state.pos - pkg.goal.state.pos, dim=-1)

    def _event(self, start):
        """Bool per episode: has this start condition happened (now)?"""
        if start.startswith("step:"):
            return self.t >= int(start[5:])
        if start.startswith("progress:"):
            done = 1 - self._dist_left() / self.start_dist
            return done >= float(start[9:])
        pkg = self.packages[0]
        if start == "contact":
            touch = [self.world.is_overlapping(a, pkg) for a in self.world.agents]
            return torch.stack(touch, dim=1).any(1)
        reach = max(self.package_length, self.package_width) / 2
        if self.ENV == "doorway":
            # signed distance of the crate centre past the wall (negative = not there yet)
            past = (pkg.state.pos[:, 0] - self.door_centre[:, 0]) * self.sx
            edge = -(reach + self.wall_thickness / 2)
            return past >= {"door_near": edge - NEAR, "door_entry": edge, "door_straddle": 0.0}[start]
        if self.ENV == "corner":
            x, y = self._local(pkg.state.pos).unbind(-1)
            entry_edge = self.corner_x - self.exit_width / 2 - reach  # crate front edge at the turn
            if start == "turn_entry":
                return x >= entry_edge
            if start == "turn_start":
                return ~self._before_turn()
            return ~self._before_turn() & (y >= self.corner_y + self.width / 2)  # turn_mid
        raise ValueError(start)

    def _update_schedule(self):
        n = len(self.world.agents)
        dev = self.world.device
        pkg = self.packages[0]
        faulty = torch.zeros(self.world.batch_dim, n, dtype=torch.bool, device=dev)
        ftype = torch.zeros(self.world.batch_dim, n, dtype=torch.long, device=dev)
        for k, f in enumerate(self.schedule):
            new = (self.trigger_step[:, k] < 0) & self._event(f["start"])
            if new.any():
                self.trigger_step[new, k] = self.t[new]
                if isinstance(f["robot"], int):
                    pick = torch.full_like(self.t, f["robot"])
                else:
                    d = torch.stack([torch.linalg.vector_norm(a.state.pos - pkg.state.pos, dim=-1)
                                     for a in self.world.agents], dim=1)
                    taken = faulty | self.faulty  # don't pick a robot that is already broken
                    if f["robot"] == "closest":
                        pick = d.masked_fill(taken, float("inf")).argmin(1)
                    else:
                        pick = d.masked_fill(taken, -1.0).argmax(1)
                self.fault_robot[new, k] = pick[new]
            started = self.trigger_step[:, k] >= 0
            active = started.clone()
            if f["duration"] is not None:
                active &= self.t < self.trigger_step[:, k] + f["duration"]
            rows = active.nonzero(as_tuple=True)[0]
            if len(rows):
                cols = self.fault_robot[rows, k]
                faulty[rows, cols] = True
                ftype[rows, cols] = FAULT_TYPES.index(f["type"]) + 1
        self.faulty = faulty
        self.fault_type = ftype

    # ---------- every step ----------
    def process_action(self, agent):
        i = self.world.agents.index(agent)
        if i == 0:
            self._update_schedule()
            self.t += 1
        u = agent.action.u
        rng = agent.action.u_range_tensor
        if self.action_noise > 0:
            u = (u + self._randn(u) * self.action_noise * rng).clamp(-rng, rng)
        code = self.fault_type[:, i].unsqueeze(-1)
        u = torch.where(code == 1, torch.zeros_like(u), u)                                   # frozen
        if (code == 2).any():
            rand = torch.rand(u.shape, generator=self.rng, device=u.device, dtype=u.dtype)
            u = torch.where(code == 2, (rand * 2 - 1) * rng, u)                              # random
        u = torch.where(code == 3, self._opposing_force(agent), u)                           # adversarial
        u = torch.where(code == 4, u * PARTIAL_POWER, u)                                     # partial
        agent.action.u = u

    def observation(self, agent):
        obs = super().observation(agent)
        if self.state_noise > 0:
            obs = obs + self._randn(obs) * self.state_noise
        return obs

    def _randn(self, like):
        return torch.randn(like.shape, generator=self.rng, device=like.device, dtype=like.dtype)

    def info(self, agent):
        out = super().info(agent)
        i = self.world.agents.index(agent)
        out["fault_mode"] = self.fault_type[:, i].float()
        return out


class ScheduledOpen(ScheduledFaults, FaultyTransport):
    ENV = "open"


class ScheduledDoorway(ScheduledFaults, DoorwayTransport):
    ENV = "doorway"


class ScheduledCorner(ScheduledFaults, CornerTransport):
    ENV = "corner"


SCENARIOS = {"open": ScheduledOpen, "doorway": ScheduledDoorway, "corner": ScheduledCorner}
