"""Train robot with MAPPO (Multi Agent Proximal Policy Optimization), each iteration it plays 10000 steps,
works out which actions were better than expected, nudges the networks
toward those actions and repeats 300 times.

Examples
  # baseline: no faults
  python -m transport.train --p_fault 0 --run_name baseline
  # fault-aware training (random faults, healthy robots don't know who is broken)
  python -m transport.train --p_fault 0.25 --run_name faults
  # oracle variant: robots observe who is broken
  python -m transport.train --p_fault 0.25 --obs_faults --run_name faults_oracle
  # doorway: robots see the door, start from the open-floor baseline
  python -m transport.train --scenario doorway --obs_door --p_fault 0 \
      --init_actor runs/baseline/policy.pt --init_actor_pad --lr 1e-4 --run_name door_healthy
  # corner: L-shaped corridor, robots see the corner, 500-step episodes
  python -m transport.train --scenario corner --obs_corner --p_fault 0 \
      --init_actor runs/baseline/policy.pt --init_actor_pad --lr 1e-4 --run_name corner_path

Outputs go to runs/<run_name>/ : policy.pt, config.json, log.csv

Default settings were tested on CPU: the no-fault baseline reaches ~75% training
success after ~1M frames (~7 min on 2 CPU cores) and ~68% deterministic
evaluation success after 1.8M frames. 300 iterations = 3M frames.
"""
import argparse, json, os, time, csv
import random

import numpy as np
import torch
from torch import nn
from tensordict.nn import TensorDictModule, NormalParamExtractor
try:  # TorchRL >= 0.15 renamed SyncDataCollector -> Collector
    from torchrl.collectors import Collector as SyncDataCollector
except ImportError:
    from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import RewardSum, TransformedEnv
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.envs.utils import check_env_specs
from torchrl.modules import MultiAgentMLP, ProbabilisticActor, TanhNormal
from torchrl.objectives import ClipPPOLoss, ValueEstimators

from transport.actor_memory import (
    FRAME_COUNT, FRAME_KEY, OBSERVATION_KEY, RepeatCurrentFrame, frame_transform, initialize_from_nominal,
)
from transport.faulty_transport import FaultyTransport
from transport.doorway import DoorwayTransport
from transport.corner import CornerTransport
from transport.position_teacher import CONTACT_HINT, ContactBurstTransport, BurstTransport, HintedActor, HINT_KEY, HINT_WIDTH

def get_args(): # define all options to type after python -m transport.train

    p = argparse.ArgumentParser()


    # environment / faults
    p.add_argument("--n_agents", type=int, default=4) #nb of robots
    p.add_argument("--p_fault", type=float, default=0.25) #chance each robot is broken in an episode
    p.add_argument("--fault_mode", default="random", choices=["random", "frozen", "adversarial", "balanced"])
    p.add_argument("--obs_faults", action="store_true", help="robots observe who is faulty") #switch (if on, robots see which one is broken)
    p.add_argument("--no_mask", action="store_true",
                   help="do NOT mask faulty robots out of the policy loss (ablation)")
                    #switch for the ablation; when on, broken robots are not removed from the loss
    p.add_argument("--max_steps", type=int, default=None, help="episode length (default 300; 500 for corner)") #episode length before giving up

    # world: open floor (original) or doorway (wall with a door, see transport/doorway.py)
    p.add_argument("--scenario", default="open", choices=["open", "doorway", "corner"])
    p.add_argument("--door_width", type=float, default=0.6, help="doorway only (crate is 0.3 wide)")
    p.add_argument("--door_y", type=float, default=0.3, help="doorway only: height of the door centre")
    p.add_argument("--mirror", type=int, default=-1, choices=[-1, 0, 1, 2, 3],
                   help="doorway only: -1 = random layout each episode, 0-3 = fixed layout")
    p.add_argument("--obs_door", action="store_true", help="doorway only: robots observe where the door is")
    # corner: L-shaped corridor (see transport/corner.py); --mirror applies here too
    p.add_argument("--corner_width", type=float, default=0.7, help="corner only: entry corridor width")
    p.add_argument("--exit_width", type=float, default=None, help="corner only: exit corridor width (default: same)")
    p.add_argument("--crate_length", type=float, default=0.3, help="corner only: crate length (width stays 0.3)")
    p.add_argument("--obs_corner", action="store_true", help="corner only: robots observe where the corner is")
    p.add_argument("--package_mass", type=float, default=10.0,
                   help="crate mass (default 10; use 20 for 8 robots to keep the same load per robot as 4 at 10)")


    # training
    p.add_argument("--num_envs", type=int, default=100)
    p.add_argument("--frames_per_batch", type=int, default=10_000)
    p.add_argument("--save_at_iter", type=int, help="Save an additional policy after this many complete updates")
    p.add_argument("--checkpoint_iters", type=int, nargs="+", default=argparse.SUPPRESS,
                   help="Save named policy checkpoints at these completed update counts")
    p.add_argument("--deterministic", action="store_true", default=argparse.SUPPRESS,
                   help="Seed all training RNGs and require deterministic PyTorch operations")
    p.add_argument("--n_iters", type=int, default=300)
    p.add_argument("--num_epochs", type=int, default=20)
    p.add_argument("--minibatch_size", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lmbda", type=float, default=0.9)
    p.add_argument("--clip_epsilon", type=float, default=0.2)
    p.add_argument("--entropy_coef", type=float, default=1e-3)
    p.add_argument("--reward_scale", type=float, default=0.1,
                   help="rewards are multiplied by this before GAE (keeps critic loss sane)")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--actor_memory", choices=["off", "current", "history"], default="off",
                   help="Original actor, or a matched four-frame actor with current-only or past observations")
    p.add_argument("--init_actor", help="Start from a trained actor with exactly matching inputs")
    p.add_argument("--init_actor_pad", action="store_true",
                   help="With --init_actor: allow extra inputs (e.g. --obs_door); their weights start at zero")
    p.add_argument("--burst_faults", action="store_true", help="Use balanced fault bursts with a local actor")
    p.add_argument("--healthy_team", action="store_true", help="Disable drive faults throughout teacher PPO")
    p.add_argument("--mask_teacher_hint", action="store_true", help="Label student states with the teacher’s healthy hint")
    p.add_argument("--distill_teacher", help="Frozen position-aware teacher directory for local action targets")
    p.add_argument("--demonstrations", help="Bank of scripted recovery actions for auxiliary imitation")
    p.add_argument("--init_nominal", metavar="POLICY_PT",
                   help="Initialize a history or fault-hint study actor from the original one-frame nominal actor")
    p.add_argument("--critic_study", action="store_true",
                   help="Use the shared study critic with matched input dimensions across ablations")
    p.add_argument("--critic_focal", action="store_true",
                   help="Mark the robot whose return the shared study critic predicts")
    p.add_argument("--critic_faults", action="store_true",
                   help="Give the study critic each robot's true fault status and mode during training")
    p.add_argument("--fault_hint", choices=["type", "type_side", CONTACT_HINT],
                   help="Train on balanced 75-step bursts with an actor-only fault and optional geometry hints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run_name", default="run")
    p.add_argument("--episode_fault_prob", type=float, default=argparse.SUPPRESS)
    p.add_argument("--fault_curriculum", type=float, nargs=4, default=argparse.SUPPRESS,
                   metavar=("P1", "P2", "P3", "P4"),
                   help="Fault probability in each training quarter")
    args = p.parse_args()
    schedule = getattr(args, "fault_curriculum", None)
    probability = getattr(args, "episode_fault_prob", None)
    if schedule is not None or probability is not None:
        if args.fault_mode != "balanced":
            p.error("Episode fault scheduling requires balanced mode")
        if schedule is not None and probability is not None:
            p.error("Choose constant probability or curriculum")
        values = schedule if schedule is not None else [probability]
        if any(not 0 <= v <= 1 for v in values):
            p.error("Fault probabilities must be in [0, 1]")
        if schedule is not None and args.n_iters % 4:
            p.error("Curriculum requires n_iters divisible by 4")
    args.critic_study = args.critic_study or args.critic_focal or args.critic_faults
    if args.critic_study and args.obs_faults:
        p.error("the critic study requires the original fault-blind actor; omit --obs_faults")
    if args.fault_hint and (args.actor_memory != "off" or args.obs_faults or args.fault_mode != "balanced"):
        p.error("--fault_hint requires --fault_mode balanced, unstacked observations and no ID flags")
    if args.init_nominal and not args.fault_hint and (not args.critic_study or args.actor_memory == "off"):
        p.error("--init_nominal requires a critic study and --actor_memory current or history")
    if args.burst_faults and args.fault_mode != "balanced":
        p.error("--burst_faults requires --fault_mode balanced")
    if args.healthy_team and args.fault_hint != "type_side":
        p.error("--healthy_team requires a position teacher")
    if args.mask_teacher_hint and not args.distill_teacher:
        p.error("--mask_teacher_hint requires --distill_teacher")
    if args.distill_teacher and (not args.burst_faults or args.fault_hint or args.obs_faults
                                 or args.actor_memory != "off" or args.device != "cpu"):
        p.error("Student distillation requires a CPU local actor and balanced bursts")
    if args.scenario != "doorway" and args.obs_door:
        p.error("--obs_door needs --scenario doorway")
    if args.scenario != "corner" and args.obs_corner:
        p.error("--obs_corner needs --scenario corner")
    if args.max_steps is None:
        args.max_steps = 500 if args.scenario == "corner" else 300
    if args.init_actor_pad and not args.init_actor:
        p.error("--init_actor_pad needs --init_actor")
    if args.init_actor and args.init_nominal:
        p.error("Choose one actor initialization")
    if args.init_actor_pad and not args.init_actor:
        p.error("--init_actor_pad requires --init_actor")
    if args.demonstrations and (args.fault_hint != "type_side" or args.device != "cpu" or not args.init_actor):
        p.error("Demonstration training requires the CPU position-aware pretrained actor")
    if args.save_at_iter is not None and not 1 <= args.save_at_iter <= args.n_iters:
        p.error("--save_at_iter must fall inside the training run")
    if any(not 1 <= it <= args.n_iters for it in getattr(args, "checkpoint_iters", ())):
        p.error("--checkpoint_iters must fall inside the training run")
    return args


def make_env(args, num_envs, device, **fault_kwargs):
    #collect task options from command line
    kw = dict(n_agents=args.n_agents, fault_mode=args.fault_mode,
              obs_faults=args.obs_faults, p_fault=args.p_fault,
              package_mass=getattr(args, "package_mass", 10.0))
    schedule = getattr(args, "fault_curriculum", None)
    probability = getattr(args, "episode_fault_prob", None)
    if schedule is not None:
        kw["episode_fault_prob"] = schedule[0]
    elif probability is not None:
        kw["episode_fault_prob"] = probability
    kw.update(fault_kwargs)

    #create the environment continuous_actions=True means robots output a force (x, y)
    #rather than choosing from fixed moves, max_steps ends an episode after 300 steps if the package hasn't arrived.
    burst = getattr(args, "burst_faults", False) or getattr(args, "fault_hint", None)
    scenario = BurstTransport() if burst else FaultyTransport()
    if getattr(args, "fault_hint", None) == CONTACT_HINT:
        scenario = ContactBurstTransport()
    if getattr(args, "healthy_team", False):
        kw["healthy_team"] = True
    if getattr(args, "scenario", "open") == "doorway":
        if burst:
            raise ValueError("doorway does not support burst faults / fault hints yet")
        scenario = DoorwayTransport()
        kw.update(door_width=args.door_width, door_y=args.door_y, mirror=args.mirror,
                  obs_door=args.obs_door)
    if getattr(args, "scenario", "open") == "corner":
        if burst:
            raise ValueError("corner does not support burst faults / fault hints yet")
        scenario = CornerTransport()
        kw.update(width=args.corner_width, exit_width=args.exit_width, crate_length=args.crate_length,
                  mirror=args.mirror, obs_corner=args.obs_corner)
    env = VmasEnv(scenario=scenario, num_envs=num_envs,
                  continuous_actions=True, max_steps=args.max_steps,
                  device=device, seed=args.seed, **kw)

    #add a running total of reward per episode, used for logging
    env = TransformedEnv(env, RewardSum(in_keys=[env.reward_key],
                                        out_keys=[("agents", "episode_reward")]))
    if getattr(args, "actor_memory", "off") == "history":
        env.append_transform(frame_transform())
    return env


def load_actor(policy, path, device, pad=False):
    """Load actor weights. With pad=True, a weight that differs only in its input size
    (e.g. (256, 11) -> (256, 13) when --obs_door or --obs_corner adds 2 inputs) is copied into the
    first columns and the extra columns start at zero, so the new actor initially
    behaves exactly like the old one."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if not pad:
        policy.load_state_dict(saved)
        return
    own = policy.state_dict()
    for k, w in saved.items():
        if k in own and own[k].shape != w.shape:
            o = own[k]
            if w.dim() == 2 and o.dim() == 2 and o.shape[0] == w.shape[0] and o.shape[1] > w.shape[1]:
                new = torch.zeros_like(o)
                new[:, : w.shape[1]] = w
                saved[k] = new
            else:
                raise ValueError(f"{k}: cannot pad {tuple(w.shape)} -> {tuple(o.shape)}")
    policy.load_state_dict(saved)


def make_policy(env, args, device, *, memory=None, nominal=False): #what each robot does
    #read sizes from env
    n_obs = env.observation_spec["agents", "observation"].shape[-1]
    n_act = env.full_action_spec_unbatched[env.action_key].shape[-1]
    memory = getattr(args, "actor_memory", "off") if memory is None else memory
    actor_key = FRAME_KEY if memory == "history" else OBSERVATION_KEY
    hint = None if nominal else getattr(args, "fault_hint", None)
    if hint:
        n_obs += HINT_WIDTH
    if memory != "off":
        n_obs *= FRAME_COUNT

    #policy network:
    #input=one robot's observations, output=means & spreads
    #centralised=False: each robot decides from its own observation only
    #share_params=True: all 4 robots use the same network weights. They are interchangeable, which learns faster
    #depth=2, num_cells=256: two hidden layers of 256 neurons, with Tanh activations
    #NormalParamExtractor splits the 4 outputs into loc (mean force) and scale (how much randomness), making scale positive
    net = nn.Sequential(
        MultiAgentMLP(n_agent_inputs=n_obs, n_agent_outputs=2 * n_act,
                      n_agents=args.n_agents, centralised=False, share_params=True,
                      device=device, depth=2, num_cells=args.hidden, activation_class=nn.Tanh),
        NormalParamExtractor(),
    )

    #tell network where to read its input in TensorDict and where to write outputs
    if memory != "off":
        # Keep the same parameter shapes and checkpoint layout in both four-frame arms.
        net = nn.Sequential(RepeatCurrentFrame() if memory == "current" else nn.Identity(), net)
    in_keys = [actor_key]
    if hint:
        net = HintedActor(net, show_side=hint != "type",
                          contact_projection_width=n_obs if hint == CONTACT_HINT else None).to(device)
        in_keys.append(HINT_KEY)
    module = TensorDictModule(net, in_keys=in_keys,
                              out_keys=[("agents", "loc"), ("agents", "scale")])

    #The actor samples each action from a bell curve centred on loc with spread scale,
    #squashed by tanh into the allowed range [-1, 1].
    #return_log_prob=True also stores how likely the sampled action was;
    #PPO needs that to compare old and new policies.
    #During evaluation, "deterministic" mode skips the sampling and uses the most likely action
    spec = env.full_action_spec_unbatched[env.action_key]
    return ProbabilisticActor(
        module=module, spec=spec, in_keys=[("agents", "loc"), ("agents", "scale")],
        out_keys=[env.action_key], distribution_class=TanhNormal,
        distribution_kwargs={"low": spec.space.low, "high": spec.space.high},
        return_log_prob=True,
    )


class StudyCritic(nn.Module):
    """A shared value function with independently switchable focal and fault inputs."""

    def __init__(self, n_agents, n_obs, hidden, focal, faults):
        super().__init__()
        self.focal = focal
        self.faults = faults
        # Every arm has the same input layout and the same number of parameters.
        # A slot contains the observation, a fault flag, and three type indicators.
        slot_size = n_obs + 4
        self.value = nn.Sequential(
            nn.Linear((n_agents + 1) * slot_size, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, observation, faulty=None, fault_mode=None):
        if self.faults:
            fault_features = torch.cat(
                [faulty.bool(), fault_mode == 1, fault_mode == 2, fault_mode == 3], dim=-1
            ).to(observation.dtype)
        else:
            fault_features = observation.new_zeros((*observation.shape[:-1], 4))
        slots = torch.cat([observation, fault_features], dim=-1)
        joint = slots.flatten(-2).unsqueeze(-2).expand(*slots.shape[:-1], -1)
        focal = slots if self.focal else torch.zeros_like(slots)
        return self.value(torch.cat([joint, focal], dim=-1))


def study_diagnostics(td):
    """Pre-update errors on this fresh rollout, in squared scaled-return units."""
    target = td.get("value_target")
    error = td.get(("agents", "state_value")) - target
    healthy = ~td.get(("agents", "info", "faulty")).bool()
    # Of all values repeated across agents, the frame mean minimizes squared error.
    # Weight healthy-only frames by the number of healthy agent targets in each.
    healthy_count = healthy.sum(dim=-2, keepdim=True).clamp_min(1)
    healthy_mean = (target * healthy).sum(dim=-2, keepdim=True) / healthy_count
    return [
        (target - target.mean(dim=-2, keepdim=True)).square().mean().item(),
        (target - healthy_mean)[healthy].square().mean().item(),
        error.square().mean().item(),
        error[healthy].square().mean().item(),
    ]


def make_critic(env, args, device):
    #value network: critic predicts how much future reward expect from current situation
    n_obs = env.observation_spec["agents", "observation"].shape[-1]
    if getattr(args, "critic_study", False):
        net = StudyCritic(args.n_agents, n_obs, args.hidden, args.critic_focal, args.critic_faults).to(device)
        keys = [("agents", "observation")]
        if args.critic_faults:
            keys.extend([("agents", "info", "faulty"), ("agents", "info", "fault_mode")])
        return TensorDictModule(net, in_keys=keys, out_keys=[("agents", "state_value")])
    net = MultiAgentMLP(n_agent_inputs=n_obs, n_agent_outputs=1, n_agents=args.n_agents,
                        centralised=True, share_params=True, device=device, depth=2,
                        num_cells=args.hidden, activation_class=nn.Tanh)
    return TensorDictModule(net, in_keys=[("agents", "observation")],
                            out_keys=[("agents", "state_value")])


def main():
    args = get_args() #read options
    if args.fault_hint or args.burst_faults or getattr(args, "deterministic", False):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed) #fix random seed so runs are repeatable
    device = torch.device(args.device) #CPU or GPU

    out = os.path.join("runs", args.run_name)
    if args.init_nominal and os.path.realpath(args.init_nominal) == os.path.realpath(os.path.join(out, "policy.pt")):
        raise ValueError("Choose a separate output run to preserve the nominal checkpoint.")

    #build the env
    env = make_env(args, args.num_envs, device)
    check_env_specs(env)
    policy = make_policy(env, args, device)
    critic = make_critic(env, args, device)
    if args.init_nominal:
        input_size = env.observation_spec[OBSERVATION_KEY].shape[-1]
        action_size = env.full_action_spec_unbatched[env.action_key].shape[-1]
        if (input_size, action_size) != (11, 2):
            raise ValueError("Nominal initialization requires the original 11 local inputs and two force outputs.")
        # Building the temporary source module must not change the sampling seed.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            nominal = make_policy(env, args, device, memory="off", nominal=True)
            initialize_from_nominal(policy, nominal, args.init_nominal,
                                    extra_inputs=HINT_WIDTH if args.fault_hint else 0)
        del nominal
    imitation = None
    if args.init_actor:
        if os.path.realpath(args.init_actor) == os.path.realpath(os.path.join(out, "policy.pt")):
            raise ValueError("Choose a separate output directory for the trained actor")
        load_actor(policy, args.init_actor, device, pad=args.init_actor_pad)
    if args.demonstrations:
        from transport.maneuver_demos import DemonstrationLoss
        imitation = DemonstrationLoss(args.demonstrations, args.seed)
    teacher = None
    if args.distill_teacher:
        from transport.student_distillation import load_teacher, label_rollout, imitation_loss
        with torch.random.fork_rng(devices=[]):
            teacher = load_teacher(args.distill_teacher, env)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as config_file:
        json.dump(vars(args), config_file, indent=2)

    #collector: run policy in env, stop after 300 bacthes (each batch: 10 000 steps)
    schedule = getattr(args, "fault_curriculum", None)
    scenario = env.base_env._env.scenario if schedule is not None else None

    collector = SyncDataCollector(env, policy, device=device, storing_device=device,
                                  frames_per_batch=args.frames_per_batch,
                                  total_frames=args.frames_per_batch * args.n_iters)
    #buffer: hold one batch and hand out random 1000step minibatches
    buffer = ReplayBuffer(storage=LazyTensorStorage(args.frames_per_batch, device=device),
                          sampler=SamplerWithoutReplacement(),
                          batch_size=args.minibatch_size)
    #PPO loss
    loss_module = ClipPPOLoss(actor_network=policy, critic_network=critic,
                              clip_epsilon=args.clip_epsilon,
                              entropy_coeff=args.entropy_coef, normalize_advantage=False)
    #tell loss where to find data in TensorDict
    loss_module.set_keys(reward=env.reward_key, action=env.action_key,
                         value=("agents", "state_value"),
                         done=("agents", "done"), terminated=("agents", "terminated"))
    #Adam:optimizer that updates weights, GAE used to compute advantages
    loss_module.make_value_estimator(ValueEstimators.GAE, gamma=args.gamma, lmbda=args.lmbda)
    optim = torch.optim.Adam(loss_module.parameters(), args.lr)

    #open log and write column names, start clock and frame counter
    log_f = open(os.path.join(out, "log.csv"), "w", newline="")
    log = csv.writer(log_f)
    diagnostic_columns = ["target_within_frame_mse", "healthy_target_within_frame_mse",
                          "value_mse_preupdate", "healthy_value_mse_preupdate"] if args.critic_study else []
    log.writerow(["iter", "frames", "mean_episode_reward", "success_rate",
                  "frac_faulty", "seconds", "loss_actor", "loss_critic", *diagnostic_columns])
    t0 = time.time()
    frames = 0

    for it, td in enumerate(collector): #start training loop
        # broadcast env-level done/terminated to every agent (needed by GAE)
        for k in ("done", "terminated"):
            td.set(("next", "agents", k),
                   td.get(("next", k)).unsqueeze(-1).expand(td.get_item_shape(("next", env.reward_key))))

        #reward scaling
        rk = ("next",) + tuple(env.reward_key) if isinstance(env.reward_key, tuple) else ("next", env.reward_key)
        td.set(rk, td.get(rk) * args.reward_scale)

        with torch.no_grad():
            loss_module.value_estimator(td, params=loss_module.critic_network_params,
                                        target_params=loss_module.target_critic_network_params)
            diagnostics = study_diagnostics(td) if args.critic_study else []
            # Faulty robots' actions were overwritten inside the env, so their
            # sampled actions never happened. Zero their advantage so they give
            # no policy-gradient signal. (Their value targets are still valid.)
            if not args.no_mask:
                faulty = td.get(("agents", "info", "faulty")).bool()
                adv = td.get("advantage")
                td.set("advantage", adv.masked_fill(faulty, 0.0))
            # normalise advantage over healthy robots only
            adv = td.get("advantage")
            healthy = ~td.get(("agents", "info", "faulty")).bool() \
                if not args.no_mask else torch.ones_like(adv, dtype=torch.bool)
            mu, sd = adv[healthy].mean(), adv[healthy].std() + 1e-8
            td.set("advantage", torch.where(healthy, (adv - mu) / sd, torch.zeros_like(adv)))

        if teacher is not None:
            label_rollout(teacher, td, mask_hint=args.mask_teacher_hint)
        buffer.extend(td.reshape(-1))
        for _ in range(args.num_epochs):
            for _ in range(args.frames_per_batch // args.minibatch_size):
                sub = buffer.sample()
                l = loss_module(sub)
                loss = l["loss_objective"] + l["loss_critic"] + l["loss_entropy"]
                if imitation is not None:
                    loss = loss + imitation(policy)
                if teacher is not None:
                    loss = loss + imitation_loss(policy, sub)
                loss.backward()
                # clip actor and critic separately so a large critic gradient
                # doesn't shrink the policy update
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                optim.step()
                optim.zero_grad()
        collector.update_policy_weights_()

        # Change the probability for future episode resets.
        # Preserve the policy, critic, optimizer and ongoing episodes.
        if schedule is not None:
            next_stage = min(3, (it + 1) * 4 // args.n_iters)
            next_prob = schedule[next_stage]
            if scenario.episode_fault_prob != next_prob:
                scenario.episode_fault_prob = next_prob
                print(f"Curriculum: next stage probability = {next_prob:.2f}",
                      flush=True)

        # ---- logging ----
        frames += td.numel()
        done = td.get(("next", "done")).squeeze(-1)
        ep_rew = td.get(("next", "agents", "episode_reward")).mean(-2).squeeze(-1)[done]
        succ_key, fault_key = ("next", "agents", "info", "success"), ("agents", "info", "faulty")
        keys = td.keys(include_nested=True)
        success = td.get(succ_key)[..., 0, 0][done] if succ_key in keys else torch.zeros(0)
        frac_faulty = td.get(fault_key).mean().item() if fault_key in keys else 0.0
        mean_rew = ep_rew.mean().item() if ep_rew.numel() else float("nan")
        sr = success.mean().item() if success.numel() else float("nan")
        secs = time.time() - t0
        log.writerow([it, frames, mean_rew, sr, frac_faulty, round(secs, 1),
                      l["loss_objective"].item(), l["loss_critic"].item(), *diagnostics])
        log_f.flush()
        print(f"iter {it:4d} | frames {frames:>10,} | ep_reward {mean_rew:8.2f} | "
              f"success {sr:5.2f} | faulty {frac_faulty:.2f} | critic {l['loss_critic'].item():7.3f} | {secs/60:6.1f} min", flush=True)
        if it + 1 == args.save_at_iter or it + 1 in getattr(args, "checkpoint_iters", ()):
            torch.save(policy.state_dict(), os.path.join(out, f"policy_{frames}.pt"))
        if it % 10 == 0:
            torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))

    torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))
    collector.shutdown()
    print("saved to", out)


if __name__ == "__main__":
    main()
