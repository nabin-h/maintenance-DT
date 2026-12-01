import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from custom_env import DEFAULT_ENV_NAME, MachineMaintenanceEnv
from evaluation import evaluate, load_reference_policy
from td3bc_machine import TD3BCAgent, TD3BCConfig


def load_extra_reference_policies(raw_paths):
    extra_reference_policies = {}
    for policy_path in raw_paths or []:
        if not policy_path:
            continue
        policy = load_reference_policy(policy_path)
        if isinstance(policy, dict) and policy.get("policy_type") == "component_threshold":
            label = f"t{int(policy.get('threshold', 2))}"
        else:
            label = Path(policy_path).stem
        extra_reference_policies[label] = policy
    return extra_reference_policies


def make_env(args):
    env = MachineMaintenanceEnv(
        num_machines=args.num_machines,
        horizon=args.horizon,
        reward_is_negative_cost=True,
        seed=args.seed,
        env_name=args.env_name,
    )
    env.seed(args.seed)
    env.action_space.seed(args.seed)
    env.observation_space.seed(args.seed)
    return env


def make_agent(args, env):
    config = TD3BCConfig(
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        discount=args.discount,
        tau=args.tau,
        policy_noise=args.policy_noise,
        noise_clip=args.noise_clip,
        policy_freq=args.policy_freq,
        alpha=args.alpha,
        hidden_dims=tuple(args.hidden_dims),
        device=args.device,
    )
    return TD3BCAgent(
        seed=args.seed,
        observations=env.observation_space.sample()[np.newaxis],
        actions=env.action_space.sample()[np.newaxis].astype(np.float32),
        config=config,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved TD3+BC checkpoint for the machine-maintenance benchmark."
    )
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--num_machines", type=int, required=True)
    parser.add_argument("--env_name", type=str, default=DEFAULT_ENV_NAME)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy_path", type=str, default=None)
    parser.add_argument("--extra_policy_paths", type=str, nargs="*", default=None)
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--policy_noise", type=float, default=0.2)
    parser.add_argument("--noise_clip", type=float, default=0.5)
    parser.add_argument("--policy_freq", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=2.5)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    env = make_env(args)
    agent = make_agent(args, env)
    agent.load(args.checkpoint_dir)

    reference_policy = None
    if args.policy_path:
        reference_policy = load_reference_policy(args.policy_path)
    extra_reference_policies = load_extra_reference_policies(args.extra_policy_paths)

    result = evaluate(
        agent,
        env,
        args.episodes,
        discount=args.discount,
        reference_policy=reference_policy,
        extra_reference_policies=extra_reference_policies,
        env_name=args.env_name,
    )
    print(json.dumps(result, indent=2))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
