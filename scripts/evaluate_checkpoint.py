import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from maintenance_dt.environment import DEFAULT_ENV_NAME, MachineMaintenanceEnv, observation_dim
from maintenance_dt.evaluation import (
    evaluate_dt_model,
    evaluate_dt_model_batched,
    evaluate_policy_fn,
    load_reference_policy,
    reference_action_for_state,
)
from maintenance_dt.model import DecisionTransformer


def policy_label(policy, fallback):
    if isinstance(policy, dict) and policy.get("policy_type") == "component_threshold":
        return f"t{int(policy.get('threshold', 2))}"
    if isinstance(policy, dict) and policy.get("policy_type") == "opportunity_two_threshold":
        return (
            f"t{int(policy['trigger'])}_o"
            f"{int(policy['opportunity_threshold'])}"
        )
    return fallback


def load_extra_reference_policies(raw_paths):
    extra_reference_policies = {}
    for policy_path in raw_paths or []:
        if not policy_path:
            continue
        policy = load_reference_policy(policy_path)
        fallback = os.path.splitext(os.path.basename(policy_path))[0]
        label = policy_label(policy, fallback)
        extra_reference_policies[label] = policy
    return extra_reference_policies


def evaluate_reference(policy, label, args):
    env = MachineMaintenanceEnv(
        num_machines=args.num_machines,
        horizon=args.horizon,
        reward_is_negative_cost=True,
        seed=args.eval_seed,
        env_name=args.env_name,
    )

    def policy_fn(observation):
        state_key = tuple(np.asarray(observation, dtype=np.int32).tolist())
        return reference_action_for_state(policy, state_key, args.num_machines)

    summary = evaluate_policy_fn(
        policy_fn=policy_fn,
        env=env,
        num_episodes=args.eval_episodes,
        discount=args.discount,
        show_progress=args.tqdm,
        progress_desc=f"Re-eval baseline {label}",
        env_name=args.env_name,
    )
    if isinstance(policy, dict):
        summary["executed_policy"] = {
            key: policy[key]
            for key in ("policy_type", "threshold", "trigger", "opportunity_threshold")
            if key in policy
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved DT checkpoint.")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--env_name", type=str, default=DEFAULT_ENV_NAME)
    parser.add_argument("--num_machines", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--eval_episodes", type=int, default=100)
    parser.add_argument("--eval_seed", type=int, default=0)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--eval_env_workers", type=int, default=1)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--desired_return", type=float, default=2000.0)
    parser.add_argument("--state_scale", type=float, default=3.0)
    parser.add_argument("--return_scale", type=float, default=1000.0)
    parser.add_argument("--n_embd", type=int, required=True)
    parser.add_argument("--n_head", type=int, required=True)
    parser.add_argument("--n_block", type=int, required=True)
    parser.add_argument("--context_len", type=int, required=True)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--diagnostic_state", type=int)
    parser.add_argument("--policy_path", type=str, default=None)
    parser.add_argument("--extra_policy_paths", type=str, nargs="*", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tqdm", action="store_true")
    args = parser.parse_args()
    if args.eval_batch_size < 1:
        raise ValueError("eval_batch_size must be positive.")
    if args.eval_env_workers < 1:
        raise ValueError("eval_env_workers must be positive.")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = DecisionTransformer(
        state_dim=observation_dim(args.num_machines, env_name=args.env_name),
        action_dim=args.num_machines,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_block=args.n_block,
        block_size=args.context_len,
        dropout=args.dropout,
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(args.checkpoint_dir, "model.pt"), map_location=device))
    model.eval()

    env = MachineMaintenanceEnv(
        num_machines=args.num_machines,
        horizon=args.horizon,
        reward_is_negative_cost=True,
        seed=args.eval_seed,
        env_name=args.env_name,
    )
    reference_policy = load_reference_policy(args.policy_path) if args.policy_path else None
    extra_reference_policies = load_extra_reference_policies(args.extra_policy_paths)
    evaluation_kwargs = {
        "model": model,
        "num_episodes": args.eval_episodes,
        "desired_return": args.desired_return,
        "state_scale": args.state_scale,
        "return_scale": args.return_scale,
        "discount": args.discount,
        "reference_policy": reference_policy,
        "extra_reference_policies": extra_reference_policies,
        "device": device,
        "show_progress": args.tqdm,
        "progress_desc": f"Re-eval {args.num_machines}m",
        "env_name": args.env_name,
        "diagnostic_state": args.diagnostic_state,
    }
    if args.eval_batch_size > 1:
        def env_factory(episode_seed: int):
            evaluation_env = MachineMaintenanceEnv(
                num_machines=args.num_machines,
                horizon=args.horizon,
                reward_is_negative_cost=True,
                seed=int(episode_seed),
                env_name=args.env_name,
            )
            evaluation_env.seed(int(episode_seed))
            evaluation_env.action_space.seed(int(episode_seed))
            evaluation_env.observation_space.seed(int(episode_seed))
            return evaluation_env

        stats = evaluate_dt_model_batched(
            env_factory=env_factory,
            eval_seed=args.eval_seed,
            eval_batch_size=args.eval_batch_size,
            eval_env_workers=args.eval_env_workers,
            **evaluation_kwargs,
        )
    else:
        stats = evaluate_dt_model(env=env, **evaluation_kwargs)
    stats["evaluation_seed"] = int(args.eval_seed)
    baselines = {}
    if reference_policy is not None:
        label = policy_label(reference_policy, "primary")
        baselines[label] = evaluate_reference(reference_policy, label, args)
    for label, policy in extra_reference_policies.items():
        baselines[label] = evaluate_reference(policy, label, args)
    stats["baseline_evaluations"] = baselines

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
