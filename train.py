"""Train robot with MAPPO (Multi Agent Proximal Policy Optimization), each iteration it plays 10000 steps, 
works out which actions were better than expected, nudges the networks 
toward those actions and repeats 300 times.

Examples
  # baseline: no faults
  python train.py --p_fault 0 --run_name baseline
  # fault-aware training (random faults, healthy robots don't know who is broken)
  python train.py --p_fault 0.25 --run_name faults
  # oracle variant: robots observe who is broken
  python train.py --p_fault 0.25 --obs_faults --run_name faults_oracle

Outputs go to runs/<run_name>/ : policy.pt, config.json, log.csv

Default settings were tested on CPU: the no-fault baseline reaches ~75% training
success after ~1M frames (~7 min on 2 CPU cores) and ~68% deterministic
evaluation success after 1.8M frames. 300 iterations = 3M frames.
"""
import argparse, json, os, time, csv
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

from faulty_transport import FaultyTransport

def get_args(): # define all options to type after python train.py

    p = argparse.ArgumentParser()
   
   
    # environment / faults
    p.add_argument("--n_agents", type=int, default=4) #nb of robots
    p.add_argument("--p_fault", type=float, default=0.25) #chance each robot is broken in an episode
    p.add_argument("--fault_mode", default="random", choices=["random", "frozen", "adversarial"]) #how broken robots behave
    p.add_argument("--obs_faults", action="store_true", help="robots observe who is faulty") #switch (if on, robots see which one is broken)
    p.add_argument("--no_mask", action="store_true",
                   help="do NOT mask faulty robots out of the policy loss (ablation)")
                    #switch for the ablation; when on, broken robots are not removed from the loss
    p.add_argument("--max_steps", type=int, default=300, help="episode length") #episode length before giving up


    # training
    p.add_argument("--num_envs", type=int, default=100)
    p.add_argument("--frames_per_batch", type=int, default=10_000)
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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run_name", default="run")
    return p.parse_args()


def make_env(args, num_envs, device, **fault_kwargs):
    #collect task options from command line
    kw = dict(n_agents=args.n_agents, fault_mode=args.fault_mode,
              obs_faults=args.obs_faults, p_fault=args.p_fault)
    kw.update(fault_kwargs)

    #create the environment continuous_actions=True means robots output a force (x, y) 
    #rather than choosing from fixed moves, max_steps ends an episode after 300 steps if the package hasn't arrived.
    env = VmasEnv(scenario=FaultyTransport(), num_envs=num_envs,
                  continuous_actions=True, max_steps=args.max_steps,
                  device=device, seed=args.seed, **kw)
    
    #add a running total of reward per episode, used for logging
    env = TransformedEnv(env, RewardSum(in_keys=[env.reward_key],
                                        out_keys=[("agents", "episode_reward")]))
    return env


def make_policy(env, args, device): #what each robot does
    #read sizes from env
    n_obs = env.observation_spec["agents", "observation"].shape[-1]
    n_act = env.full_action_spec_unbatched[env.action_key].shape[-1]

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
    module = TensorDictModule(net, in_keys=[("agents", "observation")],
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


def make_critic(env, args, device): 
    #value network: critic predicts how much future reward expect from current situation
    n_obs = env.observation_spec["agents", "observation"].shape[-1]
    net = MultiAgentMLP(n_agent_inputs=n_obs, n_agent_outputs=1, n_agents=args.n_agents,
                        centralised=True, share_params=True, device=device, depth=2,
                        num_cells=args.hidden, activation_class=nn.Tanh)
    return TensorDictModule(net, in_keys=[("agents", "observation")],
                            out_keys=[("agents", "state_value")])


def main():
    args = get_args() #read options
    torch.manual_seed(args.seed) #fix random seed so runs are repeatable
    device = torch.device(args.device) #CPU or GPU
    
    out = os.path.join("runs", args.run_name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=2)

    #build the env
    env = make_env(args, args.num_envs, device)
    check_env_specs(env)
    policy = make_policy(env, args, device)
    critic = make_critic(env, args, device)

    #collector: run policy in env, stop after 300 bacthes (each batch: 10 000 steps)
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
    log.writerow(["iter", "frames", "mean_episode_reward", "success_rate",
                  "frac_faulty", "seconds", "loss_actor", "loss_critic"])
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

        buffer.extend(td.reshape(-1))
        for _ in range(args.num_epochs):
            for _ in range(args.frames_per_batch // args.minibatch_size):
                sub = buffer.sample()
                l = loss_module(sub)
                loss = l["loss_objective"] + l["loss_critic"] + l["loss_entropy"]
                loss.backward()
                # clip actor and critic separately so a large critic gradient
                # doesn't shrink the policy update
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                optim.step()
                optim.zero_grad()
        collector.update_policy_weights_()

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
                      l["loss_objective"].item(), l["loss_critic"].item()])
        log_f.flush()
        print(f"iter {it:4d} | frames {frames:>10,} | ep_reward {mean_rew:8.2f} | "
              f"success {sr:5.2f} | faulty {frac_faulty:.2f} | critic {l['loss_critic'].item():7.3f} | {secs/60:6.1f} min", flush=True)
        if it % 10 == 0:
            torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))

    torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))
    collector.shutdown()
    print("saved to", out)


if __name__ == "__main__":
    main()
