from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import tqdm

from maintenance_dt.environment import DEFAULT_ENV_NAME, MachineMaintenanceEnv, observation_dim
from maintenance_dt.evaluation import evaluate_policy_fn, load_reference_policy
from maintenance_dt.bc import (
    MLPBCModel,
    build_state_context,
    compute_state_statistics,
    sample_bc_batch,
    select_top_percentile_trajectories,
    trajectory_sampling_probabilities,
)
from maintenance_dt.dataset import load_trajectories


def policy_label(policy, fallback: str) -> str:
    if isinstance(policy, dict) and policy.get("policy_type") == "component_threshold":
        return f"t{int(policy['threshold'])}"
    if isinstance(policy, dict) and policy.get("policy_type") == "opportunity_two_threshold":
        return f"t{int(policy['trigger'])}_o{int(policy['opportunity_threshold'])}"
    return fallback


def load_extra_reference_policies(paths: list[str] | None) -> dict[str, dict]:
    policies = {}
    for path in paths or []:
        policy = load_reference_policy(path)
        fallback = os.path.splitext(os.path.basename(path))[0]
        policies[policy_label(policy, fallback)] = policy
    return policies


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the percentile behavior-cloning control used by Decision Transformer."
    )
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--percentile", type=float, required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--env_name", default=DEFAULT_ENV_NAME)
    parser.add_argument("--num_machines", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--max_steps", type=int, default=25000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--context_len", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--n_layer", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument(
        "--lr_schedule",
        choices=["none", "warmup_constant", "warmup_cosine"],
        default="warmup_cosine",
    )
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=250)
    parser.add_argument("--eval_episodes", type=int, default=1000)
    parser.add_argument("--eval_seed", type=int, default=20000)
    parser.add_argument("--policy_path")
    parser.add_argument("--extra_policy_paths", nargs="*", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tqdm", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    all_trajectories = load_trajectories(args.dataset_path)
    state_mean, state_std = compute_state_statistics(all_trajectories)
    selected_trajectories, selection = select_top_percentile_trajectories(
        all_trajectories, args.percentile
    )
    probabilities = trajectory_sampling_probabilities(selected_trajectories)
    state_dim = observation_dim(args.num_machines, env_name=args.env_name)
    model = MLPBCModel(
        state_dim=state_dim,
        action_dim=args.num_machines,
        context_len=args.context_len,
        hidden_dim=args.hidden_dim,
        n_layer=args.n_layer,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = None
    if args.lr_schedule != "none":
        def lr_lambda(step: int) -> float:
            current_step = step + 1
            if args.warmup_steps > 0 and current_step <= args.warmup_steps:
                return float(current_step) / float(args.warmup_steps)
            if args.lr_schedule == "warmup_constant":
                return 1.0
            decay_steps = max(1, args.max_steps - args.warmup_steps)
            progress = min(
                1.0,
                max(0.0, (current_step - args.warmup_steps) / decay_steps),
            )
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lr_lambda
        )
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(args.seed)
    history = []
    start_time = time.perf_counter()

    step_iterator = range(1, args.max_steps + 1)
    if args.tqdm:
        step_iterator = tqdm.trange(1, args.max_steps + 1, desc=f"{args.percentile:g}% BC")

    model.train()
    for step in step_iterator:
        states, actions = sample_bc_batch(
            selected_trajectories,
            probabilities,
            args.batch_size,
            state_mean,
            state_std,
            args.context_len,
            rng,
            device,
        )
        action_logits = model(states)
        loss = loss_fn(action_logits, actions)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        if step == 1 or step % args.log_interval == 0 or step == args.max_steps:
            history.append(
                {
                    "step": int(step),
                    "train_loss": float(loss.detach().cpu().item()),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "elapsed_seconds": float(time.perf_counter() - start_time),
                }
            )
            with open(
                os.path.join(args.save_dir, "training_history.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(history, handle, indent=2)

    checkpoint_dir = os.path.join(args.save_dir, "final_checkpoint")
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(checkpoint_dir, "model.pt"))
    with open(
        os.path.join(checkpoint_dir, "state_normalization.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {"state_mean": state_mean.tolist(), "state_std": state_std.tolist()},
            handle,
            indent=2,
        )

    reference_policy = (
        load_reference_policy(args.policy_path) if args.policy_path else None
    )
    extra_reference_policies = load_extra_reference_policies(args.extra_policy_paths)
    evaluation_env = MachineMaintenanceEnv(
        num_machines=args.num_machines,
        horizon=args.horizon,
        reward_is_negative_cost=True,
        seed=args.eval_seed,
        env_name=args.env_name,
    )
    model.eval()

    state_history: list[np.ndarray] = []

    def reset_bc_policy() -> None:
        state_history.clear()

    def bc_policy(observation: np.ndarray) -> np.ndarray:
        state_history.append(np.asarray(observation, dtype=np.float32))
        state_context = build_state_context(
            np.stack(state_history[-args.context_len :]),
            args.context_len,
            state_mean,
            state_std,
        )
        states = torch.as_tensor(
            state_context,
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        with torch.no_grad():
            logits = model(states)
        return (torch.sigmoid(logits)[0] >= 0.5).to(torch.int32).cpu().numpy()

    evaluation = evaluate_policy_fn(
        policy_fn=bc_policy,
        env=evaluation_env,
        num_episodes=args.eval_episodes,
        discount=args.discount,
        reference_policy=reference_policy,
        extra_reference_policies=extra_reference_policies,
        show_progress=args.tqdm,
        progress_desc=f"Re-eval {args.percentile:g}% BC",
        env_name=args.env_name,
        policy_reset_fn=reset_bc_policy,
    )
    evaluation.update(
        {
            "method": "percentile_behavior_cloning_gym_mlp",
            "percentile": float(args.percentile),
            "training_seed": int(args.seed),
            "evaluation_seed": int(args.eval_seed),
            "evaluation_episodes": int(args.eval_episodes),
            "selected_checkpoint": "final",
            "training_steps": int(args.max_steps),
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
            "selection": selection,
        }
    )
    with open(
        os.path.join(args.save_dir, "final_evaluation.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(evaluation, handle, indent=2)

    run_config = vars(args).copy()
    run_config.update(
        {
            "device_used": str(device),
            "action_loss": "component-wise BCEWithLogitsLoss",
            "action_selection": "sigmoid probability >= 0.5",
            "architecture": "MLPBCModel adapted from the official Decision Transformer Gym code",
            "state_context": f"last {args.context_len} states, left padded and flattened",
            "return_conditioning": False,
            "action_history_conditioning": False,
            "state_normalization": "mean and standard deviation of the full dataset",
            "state_mean": state_mean.tolist(),
            "state_std": state_std.tolist(),
            "trajectory_ranking": "discounted episode return rtg[0]",
            "selection": selection,
        }
    )
    with open(
        os.path.join(args.save_dir, "run_config.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(run_config, handle, indent=2)

    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
