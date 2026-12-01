import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from binary_learner import BinaryLearner
from custom_env import DEFAULT_ENV_NAME, MachineMaintenanceEnv
from evaluation import evaluate, load_reference_policy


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


def make_agent(args, env):
    return BinaryLearner(
        seed=args.seed,
        observations=env.observation_space.sample()[np.newaxis],
        actions=env.action_space.sample()[np.newaxis].astype(np.float32),
        actor_lr=args.actor_lr,
        value_lr=args.value_lr,
        critic_lr=args.critic_lr,
        hidden_dims=tuple(args.hidden_dims),
        discount=args.discount,
        tau=args.tau,
        expectile=args.expectile,
        temperature=args.temperature,
        max_steps=1,
        opt_decay_schedule=args.opt_decay_schedule,
    )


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


def summarize_for_history(step, eval_stats, checkpoint_dir=None):
    return {
        'step': int(step),
        'return': float(eval_stats['discounted_return']),
        'return_std': float(eval_stats.get('discounted_return_std', np.nan)),
        'undiscounted_return': float(eval_stats['return']),
        'undiscounted_return_std': float(eval_stats.get('return_std', np.nan)),
        'length': float(eval_stats['length']),
        'length_std': float(eval_stats.get('length_std', np.nan)),
        'cost': float(eval_stats.get('discounted_cost', np.nan)),
        'cost_std': float(eval_stats.get('discounted_cost_std', np.nan)),
        'undiscounted_cost': float(eval_stats.get('cost', np.nan)),
        'undiscounted_cost_std': float(eval_stats.get('cost_std', np.nan)),
        'action_ones_per_step': float(eval_stats.get('action_ones_per_step', np.nan)),
        'action_ones_per_step_std': float(eval_stats.get('action_ones_per_step_std', np.nan)),
        'action_activation_rate': float(eval_stats.get('action_activation_rate', np.nan)),
        'action_activation_rate_std': float(eval_stats.get('action_activation_rate_std', np.nan)),
        'corrections': float(eval_stats.get('corrections', np.nan)),
        'corrections_std': float(eval_stats.get('corrections_std', np.nan)),
        'raw_invalid_action_count': float(
            eval_stats.get('raw_invalid_action_count',
                           eval_stats.get('corrections', np.nan))),
        'raw_invalid_action_count_std': float(
            eval_stats.get('raw_invalid_action_count_std',
                           eval_stats.get('corrections_std', np.nan))),
        'raw_invalid_action_rate': float(eval_stats.get('raw_invalid_action_rate', np.nan)),
        'raw_invalid_action_rate_std': float(
            eval_stats.get('raw_invalid_action_rate_std', np.nan)),
        'full_match_pct': float(eval_stats.get('full_match_pct', np.nan)),
        'full_match_pct_std': float(eval_stats.get('full_match_pct_std', np.nan)),
        'projected_full_match_pct': float(
            eval_stats.get('projected_full_match_pct',
                           eval_stats.get('full_match_pct', np.nan))),
        'projected_full_match_pct_std': float(
            eval_stats.get('projected_full_match_pct_std',
                           eval_stats.get('full_match_pct_std', np.nan))),
        'raw_full_match_pct': float(eval_stats.get('raw_full_match_pct', np.nan)),
        'raw_full_match_pct_std': float(eval_stats.get('raw_full_match_pct_std', np.nan)),
        'match_distribution': eval_stats.get('match_distribution'),
        'projected_match_distribution': eval_stats.get(
            'projected_match_distribution',
            eval_stats.get('match_distribution')),
        'raw_match_distribution': eval_stats.get('raw_match_distribution'),
        'checkpoint_dir': checkpoint_dir,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved IQL checkpoint for many trials."
    )
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--env_name", type=str, default=DEFAULT_ENV_NAME)
    parser.add_argument("--num_machines", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy_path", type=str, default=None)
    parser.add_argument("--extra_policy_paths", type=str, nargs="*", default=None)
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--value_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--opt_decay_schedule", type=str, default="none")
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
