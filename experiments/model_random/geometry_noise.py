"""Matched angular-noise fine-tuning, held-out evaluation and replay in three environments."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

import numpy as np
import torch
from experiments.database import train as dbtrain
from experiments.database import run as dbrun
from transport.database import MAX_STEPS, SCENARIOS, make_env, read_manifest
from transport.scheduled import ScheduledOpen, ScheduledDoorway, ScheduledCorner

EVENTS = {
    "open": ("contact", "progress:0.5", "progress:0.8"),
    "doorway": ("contact", "door_entry", "door_straddle"),
    "corner": ("contact", "turn_entry", "turn_mid"),
}
DURATION = 75
ARMS = ("control", "jitter", "persistent")


class AngularMixin:
    """Rotate after native noise; native faulty drives retain priority."""
    def __init__(self, probability, angle, hold, event, training=False):
        super().__init__()
        self.probability, self.angle, self.hold = probability, angle, hold
        self.event, self.training = event, training

    def make_world(self, batch_dim, device, **kwargs):
        seed = int(kwargs.get("noise_seed", 0))
        world = super().make_world(batch_dim, device, **kwargs)
        self.angular_rng = torch.Generator(device=device).manual_seed(seed + 800003)
        self.victim = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.first = torch.full_like(self.victim, -1)
        self.first_applied = self.first.clone()
        self.applied_steps = torch.zeros_like(self.victim)
        self.onset = torch.zeros_like(self.victim)
        self.mode = torch.zeros_like(self.victim)
        self.enabled = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        self.active = self.enabled.clone()
        self.angles = torch.zeros((batch_dim, DURATION), device=device)
        self.before = torch.zeros((batch_dim, 2), device=device)
        self.after = torch.zeros_like(self.before)
        self.current_angle = torch.zeros(batch_dim, device=device)
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        r = slice(None) if env_index is None else env_index
        shape, dev, g = self.victim[r].shape, self.victim.device, self.angular_rng
        self.victim[r] = torch.randint(len(self.world.agents), shape, device=dev, generator=g)
        self.enabled[r] = torch.rand(shape, device=dev, generator=g) < self.probability
        self.mode[r] = torch.randint(4, shape, device=dev, generator=g)
        self.onset[r] = torch.randint(MAX_STEPS[self.ENV] - DURATION + 1, shape,
                                      device=dev, generator=g)
        bound = torch.full(shape, float(self.angle), device=dev)
        if self.training:
            bound *= torch.where(torch.rand(shape, device=dev, generator=g) < .5, .5, 1.)
        self.angles[r] = (2 * torch.rand((*shape, DURATION), device=dev, generator=g) - 1
                          ) * bound.unsqueeze(-1) * math.pi / 180
        self.first[r] = self.first_applied[r] = -1
        self.applied_steps[r] = 0
        self.active[r] = False
        self.before[r] = self.after[r] = 0
        self.current_angle[r] = 0

    def process_action(self, agent):
        i = self.world.agents.index(agent)
        if i == 0:
            if self.event == "mixed":
                event = (self.mode == 0) & (self.t >= self.onset)
                for k, name in enumerate(EVENTS[self.ENV], 1):
                    event |= (self.mode == k) & self._event(name)
            else:
                event = self._event(self.event)
            new = self.enabled & (self.first < 0) & event
            self.first[new] = self.t[new]
            self.active.zero_()
        super().process_action(agent)
        elapsed = self.t - 1 - self.first
        hit = ((self.first >= 0) & (elapsed >= 0) & (elapsed < DURATION)
               & (self.victim == i) & ~self.faulty[:, i])
        e = self.angles.gather(1, (elapsed // self.hold).clamp(0, DURATION-1)[:, None]).squeeze(1)
        u = agent.action.u
        x, y = u.unbind(-1)
        rotated = torch.stack((e.cos()*x-e.sin()*y, e.sin()*x+e.cos()*y), -1)
        agent.action.u = torch.where(hit[:, None], rotated, u)
        self.before[hit], self.after[hit] = u[hit], rotated[hit]
        self.current_angle[hit] = e[hit]
        self.active |= hit
        self.applied_steps += hit.long()
        new = hit & (self.first_applied < 0)
        self.first_applied[new] = self.t[new] - 1


class AngularOpen(AngularMixin, ScheduledOpen):
    pass


class AngularDoorway(AngularMixin, ScheduledDoorway):
    pass


class AngularCorner(AngularMixin, ScheduledCorner):
    pass


ANGULAR = dict(open=AngularOpen, doorway=AngularDoorway, corner=AngularCorner)


def train(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--threads", type=int, default=1)
    a, rest = p.parse_known_args(argv)
    torch.set_num_threads(a.threads)
    spec = dict(probability=0. if a.arm == "control" else .75, angle=90,
                hold=15 if a.arm == "persistent" else 1, event="mixed", training=True)
    original_args, original_base = dbtrain.get_args, dbtrain.base_args

    def get_args():
        args = original_args()
        if args.robots != 4 or args.init_actor == "none":
            p.error("Use four robots and a common environment-specific initializer.")
        if Path("runs", args.run_name).exists():
            p.error("Run already exists; use a new run name.")
        if not Path(args.init_actor).is_file():
            p.error("Missing initializer: " + args.init_actor)
        if args.n_iters < 1 or args.frames_per_round < 1500:
            p.error("Use positive iterations and at least 1500 frames per round.")
        return args

    def base_args(args):
        b = original_base(args)
        b.geometry_noise_arm = a.arm
        b.angular_training = spec
        b.initializer_sha256 = hashlib.sha256(Path(args.init_actor).read_bytes()).hexdigest()
        b.manifest_sha256 = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
        return b

    with patch.object(sys, "argv", ["database_train", *rest]), \
         patch.object(dbtrain, "get_args", get_args), \
         patch.object(dbtrain, "base_args", base_args), \
         patch.dict(SCENARIOS, {k: lambda cls=v: cls(**spec) for k, v in ANGULAR.items()}):
        dbtrain.main()


def rollout(row, who, episodes, event, angle, hold, scene=None, device="cpu", *, planner=None):
    """Same rollout implementation used for metrics and optional GIF trajectory."""
    from tensordict.nn import InteractionType, set_interaction_type
    from torchrl.envs import RewardSum, TransformedEnv
    from transport.train import make_policy

    name = row["env"]
    H = MAX_STEPS[name]
    cfg = dbrun.load_config(who)
    if getattr(cfg, "dataset_env", getattr(cfg, "scenario", None)) != name or cfg.n_agents != 4:
        raise ValueError(f"{who} is not a four-robot {name} policy.")
    extra = {"obs_door": True} if name == "doorway" else {"obs_corner": True} if name == "corner" else {}
    with patch.dict(SCENARIOS, {name: lambda: ANGULAR[name](float(angle > 0), angle, hold,
                                                           "step:0" if event == "nominal" else event)}):
        env = make_env(row, num_envs=episodes, device=device, torchrl=True, **extra)
    env = TransformedEnv(env, RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]))
    try:
        policy = make_policy(env, cfg, torch.device(device))
        policy.load_state_dict(torch.load(Path("runs", who, "policy.pt"), map_location=device, weights_only=True))
        sc = env.base_env._env.scenario
        state = env.reset()
        pkg = sc.packages[0]
        delivered = torch.zeros(episodes, dtype=torch.long, device=device)
        exposure = delivered.clone()
        cross = torch.zeros(episodes, dtype=torch.bool, device=device)
        onset = torch.full_like(delivered, -1)
        first_applied = onset.clone()
        trace = None

        def arr(t):
            return t.detach().cpu().numpy().copy()

        def snap(t):
            i = scene
            trace["frames"].append(dict(t=t, pos=np.stack([arr(r.state.pos[i]) for r in sc.world.agents]),
                crate=arr(pkg.state.pos[i]), rot=float(pkg.state.rot[i].reshape(-1)[0]),
                active=bool(sc.active[i]), angle=math.degrees(float(sc.current_angle[i])),
                before=arr(sc.before[i]), after=arr(sc.after[i]), delivered=int(delivered[i]),
                cross=bool(cross[i])))

        if scene is not None:
            trace = dict(who=who, victim=int(sc.victim[scene]), radius=float(sc.agent_radius),
                         goal=arr(pkg.goal.state.pos[scene]), goal_radius=float(pkg.goal.shape.radius),
                         size=(float(sc.package_length), float(sc.package_width)),
                         walls=[(arr(w.state.pos[scene]), float(w.shape.radius)) for w in getattr(sc, "walls", [])],
                         frames=[])
            snap(0)

        with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
            for t in range(1, H+1):
                action = policy(state)
                planning = planner is not None and not delivered[planner.scene]
                if planning:
                    planner.apply(env, action, policy)
                state = env.step(action)["next"]
                if planning:
                    planner.check_step(env, state)
                running = delivered == 0
                onset[running] = sc.first[running]
                first_applied[running] = sc.first_applied[running]
                exposure[running] = sc.applied_steps[running]
                measure = dbrun.env_measure(sc, name)
                if measure is not None:
                    cross |= running & measure
                delivered[running & pkg.on_goal] = t
                if scene is not None and bool(running[scene]):
                    snap(t)
                if bool((delivered > 0).all()):
                    break
        arm = getattr(cfg, "geometry_noise_arm", "reference")
        records = [dict(**row, who=who, arm=arm, train_seed=cfg.seed, episode=i,
                        event=event, angle=angle, hold=hold, delivered=int(delivered[i] > 0),
                        capped_time=int(delivered[i]) or H, triggered=int(onset[i] >= 0),
                        onset=int(onset[i]), first_applied=int(first_applied[i]),
                        exposed=int(exposure[i] > 0), exposure_steps=int(exposure[i]),
                        crossed=int(cross[i]) if name != "open" else "")
                   for i in range(episodes)]
        return records, trace
    finally:
        env.close()


def summarize(records, out):
    nominal = {(r["who"], r["id"], r["episode"]): r for r in records if r["event"] == "nominal"}
    groups = defaultdict(list)
    for r in records:
        groups[r["who"], r["event"], r["angle"], r["hold"]].append(r)
    summary = []
    for (who,event,angle,hold), rs in groups.items():
        twins = [nominal[who,r["id"],r["episode"]] for r in rs]
        summary.append(dict(who=who, arm=rs[0]["arm"], train_seed=rs[0]["train_seed"],
            env=rs[0]["env"], event=event, angle=angle, hold=hold, episodes=len(rs),
            success_pct=100*mean(r["delivered"] for r in rs),
            fault_cost_pp=100*mean(h["delivered"]-r["delivered"] for h,r in zip(twins,rs)),
            capped_delay=mean(r["capped_time"]-h["capped_time"] for h,r in zip(twins,rs)),
            exposed_pct=100*mean(r["exposed"] for r in rs),
            crossing_pct=100*mean(r["crossed"] for r in rs) if rs[0]["env"] != "open" else ""))
    dbrun.write(str(out/"summary.csv"), summary)
    index = {(s["arm"],s["train_seed"],s["event"],s["angle"],s["hold"]):s for s in summary}
    cases = {(s["event"],s["angle"],s["hold"]) for s in summary}
    contrasts = []
    for arm in ARMS[1:]:
        for event,angle,hold in sorted(cases):
            pairs = [(s,index["control",seed,event,angle,hold]) for (a,seed,e,x,h),s in index.items()
                     if a == arm and (e,x,h) == (event,angle,hold) and ("control",seed,e,x,h) in index]
            if not pairs:
                continue
            ds = [s["success_pct"]-c["success_pct"] for s,c in pairs]
            n = len(ds)
            half = {2:12.706,3:4.303,4:3.182,5:2.776}.get(n)
            se = stdev(ds)/math.sqrt(n) if n > 1 and half else None
            contrasts.append(dict(env=pairs[0][0]["env"], arm=arm,event=event,angle=angle,hold=hold,
                paired_seeds=n,gain_pp=mean(ds),ci_low=mean(ds)-half*se if se is not None else "",
                ci_high=mean(ds)+half*se if se is not None else "",
                fault_cost_reduction_pp=mean(c["fault_cost_pp"]-s["fault_cost_pp"] for s,c in pairs)))
    if contrasts:
        dbrun.write(str(out/"contrasts.csv"), contrasts)


def evaluate(a):
    if a.episodes < 1 or a.threads < 1:
        raise ValueError("Episodes and threads must be positive.")
    torch.set_num_threads(a.threads)
    rows = read_manifest(a.manifest, split=a.split, env=a.env, robots=4, faults="healthy")
    if a.limit is not None:
        if a.split != "dev" or a.limit < 1:
            raise ValueError("--limit is only for positive-sized development pilots.")
        rows = rows[:a.limit]
    if not rows:
        raise ValueError("No matching rows.")
    cases = [("nominal",0,1)] + [(e,x,h) for e in EVENTS[a.env] for x in a.angles for h in a.holds]
    if a.nominal_only:
        cases = cases[:1]
    # Do not silently pair arms that started from different weights or budgets.
    configs = [dbrun.load_config(w) for w in a.who]
    paired = defaultdict(list)
    for cfg in configs:
        if getattr(cfg, "geometry_noise_arm", None):
            paired[cfg.seed].append(cfg)
    for seed, group in paired.items():
        for key in ("initializer_sha256", "manifest_sha256", "n_iters", "frames_per_batch", "lr"):
            if len({getattr(c, key) for c in group}) != 1:
                raise ValueError(f"Unmatched training setup for seed {seed}: {key}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"protocol.json").write_text(json.dumps(vars(a), indent=2))
    records = []
    with (out/"episodes.csv").open("w", newline="") as f:
        writer = None
        for who in a.who:
            for event,angle,hold in cases:
                for row in rows:
                    rs,_ = rollout(row,who,a.episodes,event,angle,hold,device=a.device)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=rs[0].keys())
                        writer.writeheader()
                    writer.writerows(rs)
                    f.flush()
                    records.extend(rs)
                print(who,event,angle,hold,flush=True)
    summarize(records,out)


def replay(a):
    torch.set_num_threads(a.threads)
    rows = read_manifest(a.manifest, id=a.id, robots=4, faults="healthy")
    if len(rows) != 1 or not 0 <= a.scene < a.episodes:
        raise ValueError("Use a healthy four-robot mission ID and valid scene.")
    row = rows[0]
    if a.event != "nominal" and a.event not in EVENTS[row["env"]]:
        raise ValueError("Event not valid for selected geometry.")
    if a.event == "nominal":
        a.angle, a.hold = 0, 1
    traces = []
    expected = None
    if a.benchmark:
        protocol = json.loads((Path(a.benchmark)/"protocol.json").read_text())
        if protocol["episodes"] != a.episodes or protocol["env"] != row["env"]:
            raise ValueError("Match benchmark batch size and environment exactly.")
        with (Path(a.benchmark)/"episodes.csv").open() as f:
            expected = list(csv.DictReader(f))
    for who in a.who:
        records,tr = rollout(row,who,a.episodes,a.event,a.angle,a.hold,a.scene)
        record = records[a.scene]
        if expected is not None:
            hits = [r for r in expected if r["who"]==who and r["id"]==a.id
                    and r["event"]==a.event and int(r["episode"])==a.scene
                    and int(r["angle"])==a.angle and int(r["hold"])==a.hold]
            if len(hits)!=1 or any(int(hits[0][k])!=record[k] for k in
                                  ("delivered","capped_time","first_applied","exposure_steps")):
                raise RuntimeError("Replay does not match benchmark; check batch size and checkpoint.")
        print(who,record["delivered"],record["capped_time"],record["first_applied"],flush=True)
        traces.append(tr)
    from experiments.model_random.geometry_replay import render
    render(traces, row, a)


def main():
    if len(sys.argv)>1 and sys.argv[1]=="train":
        return train(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--env",choices=EVENTS,required=True)
    e.add_argument("--split",choices=("dev","test"),required=True)
    e.add_argument("--out",required=True)
    e.add_argument("--angles",nargs="+",type=int,choices=(45,90),default=[90])
    e.add_argument("--holds",nargs="+",type=int,choices=(1,15,75),default=[1,15,75])
    e.add_argument("--limit",type=int)
    e.add_argument("--nominal-only",action="store_true")
    e.add_argument("--device",default="cpu")
    r = sub.add_parser("replay")
    r.add_argument("--id",required=True)
    r.add_argument("--event",required=True)
    r.add_argument("--angle",type=int,choices=(45,90),default=90)
    r.add_argument("--hold",type=int,choices=(1,15,75),default=75)
    r.add_argument("--scene",type=int,default=0)
    r.add_argument("--stride",type=int,default=3)
    r.add_argument("--fps",type=int,default=15)
    r.add_argument("--benchmark")
    r.add_argument("--out",required=True)
    for q in (e,r):
        q.add_argument("--manifest",default=dbtrain.MANIFEST)
        q.add_argument("--who",nargs="+",required=True)
        q.add_argument("--episodes",type=int,default=5)
        q.add_argument("--threads",type=int,default=1)
    a = p.parse_args()
    evaluate(a) if a.command=="evaluate" else replay(a)


if __name__=="__main__":
    main()
