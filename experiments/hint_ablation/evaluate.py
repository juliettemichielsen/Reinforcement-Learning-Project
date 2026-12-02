"""Fork identical transport states to measure the causal delivery cost of the fault."""

import argparse
import hashlib
from pathlib import Path
import tempfile
import time

import torch
import vmas
from tensordict import TensorDict
from torch.nn.functional import normalize

from transport.actor_memory import OBSERVATION_KEY
from experiments.protocol import EPISODES, HORIZON, ROOT, SEEDS, write_csv
from transport.faulty_transport import FaultyTransport
from transport.position_teacher import BURST_LENGTH, active_contact
from experiments.students.train import NOMINAL, OUTPUT, verify
from transport.teacher_rollout import load_actor

LAYOUTS = (831401, 831419)
ONSETS = (0, 75)
RESULTS = OUTPUT / "hint_ablation"


class Branch:
    def __init__(self, layout, horizon=HORIZON):
        self.horizon = horizon
        self.env = vmas.make_env(
            scenario=FaultyTransport(),
            num_envs=EPISODES,
            n_agents=4,
            continuous_actions=True,
            device="cpu",
            seed=layout,
            n_faulty=0,
            fault_mode="adversarial",
        )
        self.observe(self.env.reset())
        self.time = torch.full((EPISODES,), horizon + 1)
        self.distance = self.current_distance()

    def observe(self, observations):
        self.obs = torch.stack(observations, dim=1)
        self.input = TensorDict({"agents": {"observation": self.obs}}, batch_size=[EPISODES])

    @property
    def crate(self):
        return self.env.scenario.packages[0]

    def current_distance(self):
        return (self.crate.goal.state.pos - self.crate.state.pos).norm(dim=-1)

    def step(self, action, step):
        obs, _, _, info = self.env.step(list(action.unbind(1)))
        pending = self.time > self.horizon
        self.distance = torch.where(pending, self.current_distance(), self.distance)
        self.time.masked_fill_(pending & info[0]["success"].bool().reshape(-1), step + 1)
        self.observe(obs)

    def fingerprint(self):
        state = [self.obs, self.time, self.distance, self.env.scenario.faulty]
        for ent in self.env.scenario.world.entities:
            state.extend([ent.state.pos, ent.state.vel, ent.state.rot, ent.state.ang_vel])
        return hashlib.sha256(b"".join(t.contiguous().numpy().tobytes() for t in state)).hexdigest()


def commands(actor, branch):
    return actor.get_dist(branch.input).deterministic_sample


@torch.no_grad()
def fork(layout, onset, driver, nominal, probes):
    clean, fault = Branch(layout), Branch(layout)
    victim = torch.randint(4, (EPISODES,), generator=torch.Generator().manual_seed(layout + 1))
    unaffected = torch.arange(4) != victim[:, None]
    first_touch = torch.full((EPISODES,), -1)
    measures = {role: torch.zeros(EPISODES, 3, dtype=torch.float64) for role in probes}
    counts = torch.zeros(EPISODES, dtype=torch.long)
    end = HORIZON if not probes else onset + BURST_LENGTH
    for step in range(end):
        if step == onset:
            signature = clean.fingerprint()
            if signature != fault.fingerprint():
                raise ValueError("Unequal fork states")
            start_distance = clean.distance.clone()
            fault.env.scenario.faulty[torch.arange(EPISODES), victim] = True
        if step == onset + BURST_LENGTH:
            fault.env.scenario.faulty.zero_()
        controller = nominal if step < onset else driver
        a, b = commands(controller, clean), commands(controller, fault)
        if step <= onset and not torch.equal(a, b):
            raise ValueError("Local actions changed before observable physics diverged")
        if probes and onset <= step < onset + BURST_LENGTH:
            both_running = (clean.time > HORIZON) & (fault.time > HORIZON)
            first_touch.masked_fill_(
                (first_touch < 0) & both_running & active_contact(fault.env.scenario), step
            )
            elapsed = step - first_touch
            eligible = (first_touch >= 0) & (elapsed >= 1) & (elapsed <= 20) & both_running
            mask = eligible[:, None] & unaffected
            counts += mask.sum(1)
            if mask.any():
                axis = normalize(clean.crate.goal.state.pos - clean.crate.state.pos, dim=-1)
                for role, actor in probes.items():
                    ref = commands(actor, clean)
                    delta = commands(actor, fault) - ref
                    values = torch.stack(
                        [delta.norm(dim=-1), (delta * axis[:, None]).sum(-1), ref.norm(dim=-1)], dim=-1
                    )
                    measures[role] += (values.double() * mask[..., None]).sum(1)
        clean.step(a, step)
        fault.step(b, step)
        if step + 1 == onset + BURST_LENGTH:
            clean_progress = start_distance - clean.distance
            fault_progress = start_distance - fault.distance
    if probes:
        rows = [
            dict(
                scene=i,
                role=role,
                first_contact=int(first_touch[i]),
                decisions=int(counts[i]),
                sum_change=float(v[i, 0]),
                sum_goal_component=float(v[i, 1]),
                sum_clean_magnitude=float(v[i, 2]),
            )
            for role, v in measures.items()
            for i in range(EPISODES)
        ]
    else:
        rows = [
            dict(
                scene=i,
                victim=int(victim[i]),
                clean_step=int(clean.time[i]),
                fault_step=int(fault.time[i]),
                clean_progress=float(clean_progress[i]),
                fault_progress=float(fault_progress[i]),
            )
            for i in range(EPISODES)
        ]
    return signature, rows


def evaluate_seed(seed):
    actors = {}
    for role, run_arm in (("real", "student"), ("masked", "masked")):
        run = OUTPUT / f"{run_arm}_s{seed}"
        verify(run, run_arm, seed)
        actor, _ = load_actor(run, "cpu")
        if list(actor.in_keys) != [OBSERVATION_KEY]:
            raise ValueError("Privileged input in evaluated actor")
        actors[role] = actor
    nominal, _ = load_actor(ROOT / NOMINAL.parent, "cpu")
    scenes, actions = [], []
    for layout in LAYOUTS:
        for onset in ONSETS:
            common = dict(seed=seed, layout=layout, onset=onset)
            reference, probe = fork(layout, onset, nominal, nominal, actors)
            actions.extend(dict(**common, **r) for r in probe)
            for role, actor in actors.items():
                signature, rows = fork(layout, onset, actor, nominal, {})
                if signature != reference:
                    raise ValueError("Student and nominal probes did not share the switch state")
                scenes.extend(dict(**common, role=role, fork_hash=signature, **r) for r in rows)
    return scenes, actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(exist_ok=True)
    for seed in SEEDS:
        dest = RESULTS / f"eval_s{seed}"
        if dest.exists():
            continue
        while args.wait and not (OUTPUT / f"masked_s{seed}").is_dir():
            time.sleep(5)
        scenes, actions = evaluate_seed(seed)
        with tempfile.TemporaryDirectory(dir=RESULTS) as tmp:
            stage = Path(tmp) / "eval"
            stage.mkdir()
            write_csv(stage / "delivery_forks.csv", scenes)
            write_csv(stage / "push_probe.csv", actions)
            stage.rename(dest)
        print(f"Verified and evaluated forked states for seed {seed}", flush=True)
