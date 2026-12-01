import argparse
import json
import os
import re
import shutil
import time
import math

import numpy as np
import torch
import torch.nn as nn
import tqdm

from maintenance_dt.environment import (
    DEFAULT_ENV_NAME,
    MachineMaintenanceEnv,
    get_env_spec,
    opportunity_threshold_policy,
    random_viable_action,
    threshold_policy,
)
from maintenance_dt.evaluation import (
    evaluate_dt_model,
    evaluate_dt_model_batched,
    evaluate_policy_fn,
    load_reference_policy,
    reference_action_for_state,
)
from maintenance_dt.dataset import compute_prompt_statistics, get_batch, load_trajectories, split_trajectories
from maintenance_dt.evaluation_mode import evaluate_without_dropout
from maintenance_dt.model import DecisionTransformer


def build_parser(defaults=None):
    parser = argparse.ArgumentParser(description="Train Decision Transformer on the machine benchmark.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default="./runs/dt_machine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env_name", type=str, default=DEFAULT_ENV_NAME)
    parser.add_argument("--num_machines", type=int, default=25)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument(
        "--eval_seed",
        type=int,
        default=None,
        help=(
            "Base seed for checkpoint rollouts. Batched evaluation assigns "
            "episode i seed eval_seed+i and reuses that block at every checkpoint."
        ),
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=1,
        help="Number of independent rollout environments sharing each model call.",
    )
    parser.add_argument(
        "--eval_env_workers",
        type=int,
        default=1,
        help="Thread workers used to step independent evaluation environments.",
    )
    parser.add_argument("--log_interval", type=int, default=500)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--checkpoint_interval", type=int, default=5000)
    parser.add_argument("--eval_steps", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_steps", type=int, default=100000)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument(
        "--lr_schedule",
        type=str,
        default="warmup_cosine",
        choices=["none", "warmup_constant", "warmup_cosine", "resume_cosine"],
    )
    parser.add_argument(
        "--min_learning_rate",
        type=float,
        default=0.0,
        help=(
            "Terminal learning rate for resume_cosine. That schedule is only "
            "valid when resuming and decays over the continuation interval."
        ),
    )
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--n_embd", type=int, default=256)
    parser.add_argument("--n_head", type=int, default=8)
    parser.add_argument("--n_block", type=int, default=8)
    parser.add_argument("--context_len", type=int, default=64)
    parser.add_argument(
        "--batch_sampling",
        type=str,
        default="random_start",
        choices=["random_start", "full_episode"],
        help=(
            "Training/validation subsequence construction. random_start matches "
            "original DT; full_episode forces the start index to zero."
        ),
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--desired_return", type=float, default=2000.0)
    parser.add_argument(
        "--desired_return_mode",
        type=str,
        default="fixed",
        choices=[
            "fixed", "min", "max", "p10", "p20", "p25", "median",
            "p75", "p80", "p90", "p95", "best10_mean",
            "best10_return_mean", "mean",
        ],
    )
    parser.add_argument("--return_scale", type=float, default=1000.0)
    parser.add_argument("--state_scale", type=float, default=3.0)
    parser.add_argument("--train_fraction", type=float, default=0.8)
    parser.add_argument("--eval_iters", type=int, default=50)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--policy_path", type=str, default=None)
    parser.add_argument("--extra_policy_paths", type=str, default=None)
    parser.add_argument("--resume_checkpoint_dir", type=str, default=None)
    parser.add_argument("--resume_step", type=int, default=None)
    parser.add_argument("--restart_lr_on_resume", action="store_true")
    parser.add_argument("--run_baseline_eval", action="store_true", default=True)
    parser.add_argument("--tqdm", action="store_true")
    if defaults:
        parser.set_defaults(**defaults)
    return parser
def parse_args():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=str, default=None)
    bootstrap_args, remaining = bootstrap.parse_known_args()

    defaults = None
    if bootstrap_args.config:
        with open(bootstrap_args.config, "r", encoding="utf-8") as f:
            defaults = json.load(f)

    parser = build_parser(defaults=defaults)
    args = parser.parse_args()
    if not args.dataset_path:
        parser.error("--dataset_path is required")
    return args


def checkpoint_dir(save_dir: str, step: int) -> str:
    return os.path.join(save_dir, "checkpoints", f"step_{step:07d}")


def best_checkpoint_dir(save_dir: str) -> str:
    return os.path.join(save_dir, "checkpoints", "best")


def infer_resume_step(checkpoint_dir_str: str) -> int:
    match = re.search(r"step_(\d+)", checkpoint_dir_str)
    if match is None:
        raise ValueError(
            "Could not infer resume step from checkpoint directory name. "
            "Pass --resume_step explicitly.")
    return int(match.group(1))


def save_checkpoint(model, optimizer, checkpoint_path: str, step: int) -> None:
    os.makedirs(checkpoint_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(checkpoint_path, "model.pt"))
    torch.save(optimizer.state_dict(), os.path.join(checkpoint_path, "optimizer.pt"))
    torch.save({"step": int(step)}, os.path.join(checkpoint_path, "training_state.pt"))


def load_checkpoint(model, optimizer, checkpoint_path: str, device: str) -> int:
    model.load_state_dict(torch.load(os.path.join(checkpoint_path, "model.pt"), map_location=device))
    optimizer.load_state_dict(
        torch.load(os.path.join(checkpoint_path, "optimizer.pt"), map_location=device)
    )
    training_state = torch.load(
        os.path.join(checkpoint_path, "training_state.pt"),
        map_location=device,
    )
    return int(training_state.get("step", 0))


def estimate_loss(model,
                  train_trajectories,
                  val_trajectories,
                  batch_size,
                  block_size,
                  device,
                  eval_iters,
                  return_scale=1.0,
                  state_scale=1.0,
                  sampling_strategy="random_start"):
    out = {}
    model.eval()
    with torch.no_grad():
        for split in ["train", "val"]:
            trajectories = train_trajectories if split == "train" else val_trajectories
            losses = torch.zeros(eval_iters, device=device)
            for k in range(eval_iters):
                states, actions, rtg, timesteps, mask = get_batch(
                    trajectories,
                    batch_size,
                    block_size,
                    device,
                    return_scale=return_scale,
                    state_scale=state_scale,
                    sampling_strategy=sampling_strategy,
                )
                action_targets = actions.float()
                action_logits = model(states, actions, rtg, timesteps, attention_mask=mask)
                action_logits = action_logits.view(-1, action_logits.size(-1))
                action_targets = action_targets.view(-1, action_logits.size(-1))
                loss_fn = nn.BCEWithLogitsLoss(reduction="none")
                raw_loss = loss_fn(action_logits, action_targets)
                mask_expanded = mask.unsqueeze(-1).expand(-1, -1, action_logits.size(-1)).reshape(
                    -1, action_logits.size(-1)
                )
                loss = (raw_loss * mask_expanded).sum() / mask_expanded.sum()
                losses[k] = loss
            out[split] = float(losses.mean().item())
    model.train()
    return out


def evaluate_dt_model_without_dropout(model, **kwargs):
    """Run rollout evaluation in eval mode and restore the caller's mode."""
    eval_batch_size = int(kwargs.pop("eval_batch_size", 1))
    eval_env_workers = int(kwargs.pop("eval_env_workers", 1))
    eval_seed = kwargs.pop("eval_seed", None)
    env_factory = kwargs.pop("env_factory", None)
    if eval_batch_size > 1:
        if eval_seed is None:
            raise ValueError("Batched evaluation requires eval_seed.")
        if env_factory is None:
            raise ValueError("Batched evaluation requires env_factory.")
        kwargs.pop("env", None)
        return evaluate_without_dropout(
            model,
            evaluate_dt_model_batched,
            env_factory=env_factory,
            eval_seed=int(eval_seed),
            eval_batch_size=eval_batch_size,
            eval_env_workers=eval_env_workers,
            **kwargs,
        )
    return evaluate_without_dropout(model, evaluate_dt_model, **kwargs)


def build_eval_row(step: int, eval_stats, checkpoint_dir_value=None):
    row = {
        "step": int(step),
        "return": float(eval_stats["discounted_return"]),
        "discounted_return": float(eval_stats["discounted_return"]),
        "return_std": float(eval_stats.get("discounted_return_std", np.nan)),
        "discounted_return_std": float(
            eval_stats.get("discounted_return_std", np.nan)
        ),
        "undiscounted_return": float(eval_stats["undiscounted_return"]),
        "undiscounted_return_std": float(
            eval_stats.get("undiscounted_return_std", np.nan)
        ),
        "length": float(eval_stats["length"]),
        "length_std": float(eval_stats.get("length_std", np.nan)),
        "cost": float(eval_stats.get("discounted_cost", np.nan)),
        "discounted_cost": float(eval_stats.get("discounted_cost", np.nan)),
        "cost_std": float(eval_stats.get("discounted_cost_std", np.nan)),
        "discounted_cost_std": float(
            eval_stats.get("discounted_cost_std", np.nan)
        ),
        "undiscounted_cost": float(eval_stats.get("undiscounted_cost", np.nan)),
        "undiscounted_cost_std": float(
            eval_stats.get("undiscounted_cost_std", np.nan)
        ),
        "action_ones_per_step": float(eval_stats.get("action_ones_per_step", np.nan)),
        "action_ones_per_step_std": float(eval_stats.get("action_ones_per_step_std", np.nan)),
        "action_activation_rate": float(eval_stats.get("action_activation_rate", np.nan)),
        "action_activation_rate_std": float(eval_stats.get("action_activation_rate_std", np.nan)),
        "corrections": float(eval_stats.get("corrections", np.nan)),
        "corrections_std": float(eval_stats.get("corrections_std", np.nan)),
        "raw_invalid_action_count": float(
            eval_stats.get("raw_invalid_action_count", eval_stats.get("corrections", np.nan))
        ),
        "raw_invalid_action_count_std": float(
            eval_stats.get("raw_invalid_action_count_std", eval_stats.get("corrections_std", np.nan))
        ),
        "raw_invalid_action_rate": float(eval_stats.get("raw_invalid_action_rate", np.nan)),
        "raw_invalid_action_rate_std": float(eval_stats.get("raw_invalid_action_rate_std", np.nan)),
        "full_match_pct": float(eval_stats.get("full_match_pct", np.nan)),
        "full_match_pct_std": float(eval_stats.get("full_match_pct_std", np.nan)),
        "projected_full_match_pct": float(
            eval_stats.get("projected_full_match_pct", eval_stats.get("full_match_pct", np.nan))
        ),
        "projected_full_match_pct_std": float(
            eval_stats.get("projected_full_match_pct_std", eval_stats.get("full_match_pct_std", np.nan))
        ),
        "raw_full_match_pct": float(eval_stats.get("raw_full_match_pct", np.nan)),
        "raw_full_match_pct_std": float(eval_stats.get("raw_full_match_pct_std", np.nan)),
        "match_distribution": eval_stats.get("match_distribution"),
        "projected_match_distribution": eval_stats.get(
            "projected_match_distribution",
            eval_stats.get("match_distribution"),
        ),
        "raw_match_distribution": eval_stats.get("raw_match_distribution"),
        "checkpoint_dir": checkpoint_dir_value,
        "is_best_so_far": False,
    }
    for key in (
        "evaluation_seed",
        "evaluation_batch_size",
        "evaluation_environment_workers",
    ):
        if key in eval_stats:
            row[key] = eval_stats[key]
    for key, value in eval_stats.items():
        if key.startswith((
            "full_match_pct_",
            "projected_full_match_pct_",
            "raw_full_match_pct_",
            "match_distribution_",
            "projected_match_distribution_",
            "raw_match_distribution_",
        )):
            row[key] = value
    return row


def reference_policy_action(reference_policy, observation, action_dim: int):
    state_key = tuple(np.asarray(observation, dtype=np.int32).tolist())
    return reference_action_for_state(reference_policy, state_key, action_dim)


def primary_baseline_label(reference_policy) -> str:
    if isinstance(reference_policy, dict):
        policy_type = reference_policy.get("policy_type")
        if policy_type == "opportunity_two_threshold":
            return (
                f"opportunity_t{int(reference_policy['trigger'])}_o"
                f"{int(reference_policy['opportunity_threshold'])}"
            )
    return "threshold"


def load_extra_reference_policies(policy_paths):
    extra_reference_policies = {}
    for policy_path in policy_paths or []:
        if not policy_path:
            continue
        policy = load_reference_policy(policy_path)
        if isinstance(policy, dict) and policy.get("policy_type") == "component_threshold":
            label = f"t{int(policy.get('threshold', 2))}"
        elif isinstance(policy, dict) and policy.get("policy_type") == "opportunity_two_threshold":
            label = (
                f"t{int(policy['trigger'])}_o"
                f"{int(policy['opportunity_threshold'])}"
            )
        else:
            label = os.path.splitext(os.path.basename(policy_path))[0]
        extra_reference_policies[label] = policy
    return extra_reference_policies


def resolve_desired_return(desired_return_mode: str, desired_return_value: float, trajectories):
    prompt_stats = compute_prompt_statistics(trajectories)
    if desired_return_mode == "fixed":
        return float(desired_return_value), prompt_stats
    if desired_return_mode not in prompt_stats:
        raise ValueError(
            f"Unsupported desired_return_mode={desired_return_mode}. "
            f"Expected one of: fixed, {', '.join(sorted(prompt_stats.keys()))}"
        )
    return float(prompt_stats[desired_return_mode]), prompt_stats


def build_lr_scheduler(
    optimizer,
    lr_schedule: str,
    warmup_steps: int,
    total_steps: int,
    completed_steps: int = 0,
):
    if lr_schedule == "none":
        return None

    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(1, int(total_steps))

    def lr_lambda(step: int) -> float:
        current_step = step + 1
        if warmup_steps > 0 and current_step <= warmup_steps:
            return float(current_step) / float(warmup_steps)
        if lr_schedule == "warmup_constant":
            return 1.0
        if lr_schedule == "warmup_cosine":
            decay_steps = max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, (current_step - warmup_steps) / decay_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"Unsupported lr_schedule={lr_schedule}")

    completed_steps = max(0, int(completed_steps))
    if completed_steps:
        for param_group in optimizer.param_groups:
            param_group.setdefault("initial_lr", param_group["lr"])
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda,
        last_epoch=completed_steps - 1,
    )


def restart_lr_scheduler(
    optimizer,
    learning_rate: float,
    lr_schedule: str,
    warmup_steps: int,
    continuation_steps: int,
):
    if continuation_steps < 1:
        raise ValueError("continuation_steps must be positive")
    for param_group in optimizer.param_groups:
        param_group["lr"] = float(learning_rate)
        param_group["initial_lr"] = float(learning_rate)
    return build_lr_scheduler(
        optimizer,
        lr_schedule=lr_schedule,
        warmup_steps=warmup_steps,
        total_steps=continuation_steps,
    )


def build_resume_cosine_scheduler(
    optimizer,
    learning_rate: float,
    min_learning_rate: float,
    continuation_steps: int,
):
    if continuation_steps < 1:
        raise ValueError("continuation_steps must be positive")
    if min_learning_rate < 0:
        raise ValueError("min_learning_rate must be non-negative")
    if min_learning_rate > learning_rate:
        raise ValueError("min_learning_rate cannot exceed learning_rate")
    for param_group in optimizer.param_groups:
        param_group["lr"] = float(learning_rate)
        param_group["initial_lr"] = float(learning_rate)
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(continuation_steps),
        eta_min=float(min_learning_rate),
    )


def main() -> None:
    args = parse_args()
    if args.eval_episodes < 1:
        raise ValueError("eval_episodes must be positive.")
    if args.eval_batch_size < 1:
        raise ValueError("eval_batch_size must be positive.")
    if args.eval_env_workers < 1:
        raise ValueError("eval_env_workers must be positive.")

    os.makedirs(args.save_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    run_start_time = time.perf_counter()
    train_wall_time_sec = 0.0
    eval_wall_time_sec = 0.0
    custom_eval_steps = None
    if args.eval_steps:
        custom_eval_steps = {int(item.strip()) for item in args.eval_steps.split(",") if item.strip()}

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

    checkpoint_eval_seed = (
        int(args.eval_seed) if args.eval_seed is not None else int(args.seed)
    )

    def checkpoint_eval_env_factory(episode_seed: int):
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

    trajectories = load_trajectories(args.dataset_path)
    train_trajectories, val_trajectories = split_trajectories(
        trajectories,
        train_fraction=args.train_fraction,
        seed=args.seed,
        shuffle=True,
    )
    desired_return_value, prompt_stats = resolve_desired_return(
        args.desired_return_mode,
        args.desired_return,
        train_trajectories,
    )

    if len(train_trajectories) == 0 or len(train_trajectories[0]["states"]) == 0:
        raise ValueError("Training trajectories are empty; cannot infer DT state dimension.")
    state_dim = int(np.asarray(train_trajectories[0]["states"][0]).shape[-1])

    model = DecisionTransformer(
        state_dim=state_dim,
        action_dim=args.num_machines,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_block=args.n_block,
        block_size=args.context_len,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    reference_policy = None
    if args.policy_path:
        reference_policy = load_reference_policy(args.policy_path)
    extra_reference_policies = load_extra_reference_policies(
        [item.strip() for item in args.extra_policy_paths.split(",")] if args.extra_policy_paths else []
    )

    baseline_stats = {}
    if args.run_baseline_eval and args.resume_checkpoint_dir is None:
        baseline_random_env = MachineMaintenanceEnv(
            num_machines=args.num_machines,
            horizon=args.horizon,
            reward_is_negative_cost=True,
            seed=args.seed,
            env_name=args.env_name,
        )
        baseline_threshold_env = MachineMaintenanceEnv(
            num_machines=args.num_machines,
            horizon=args.horizon,
            reward_is_negative_cost=True,
            seed=args.seed,
            env_name=args.env_name,
        )
        baseline_opportunity_env = MachineMaintenanceEnv(
            num_machines=args.num_machines,
            horizon=args.horizon,
            reward_is_negative_cost=True,
            seed=args.seed,
            env_name=args.env_name,
        )

        eval_start_time = time.perf_counter()
        baseline_stats["random_viable"] = evaluate_policy_fn(
            lambda obs: random_viable_action(obs, rng=baseline_random_env._rng, env_name=args.env_name),
            baseline_random_env,
            args.eval_episodes,
            discount=args.discount,
            reference_policy=reference_policy,
            extra_reference_policies=extra_reference_policies,
            show_progress=args.tqdm,
            progress_desc="Baseline random",
            env_name=args.env_name,
        )
        baseline_threshold_fn = (
            lambda obs: reference_policy_action(
                reference_policy, obs, args.num_machines
            )
            if reference_policy is not None
            else threshold_policy(obs, env_name=args.env_name)
        )
        primary_label = primary_baseline_label(reference_policy)
        baseline_stats[primary_label] = evaluate_policy_fn(
            baseline_threshold_fn,
            baseline_threshold_env,
            args.eval_episodes,
            discount=args.discount,
            reference_policy=reference_policy,
            extra_reference_policies=extra_reference_policies,
            show_progress=args.tqdm,
            progress_desc=f"Baseline {primary_label}",
            env_name=args.env_name,
        )
        if isinstance(reference_policy, dict):
            baseline_stats[primary_label]["executed_policy"] = {
                key: reference_policy[key]
                for key in ("policy_type", "threshold", "trigger", "opportunity_threshold")
                if key in reference_policy
            }
        environment_spec = get_env_spec(args.env_name)
        if "opportunity_trigger" in environment_spec:
            trigger = int(environment_spec["opportunity_trigger"])
            opportunity_threshold = int(environment_spec["opportunity_threshold"])
            opportunity_label = f"opportunity_t{trigger}_o{opportunity_threshold}"
            if opportunity_label not in baseline_stats:
                baseline_stats[opportunity_label] = (
                    evaluate_policy_fn(
                        lambda obs: opportunity_threshold_policy(
                            obs,
                            trigger=trigger,
                            opportunity_threshold=opportunity_threshold,
                            env_name=args.env_name,
                        ),
                        baseline_opportunity_env,
                        args.eval_episodes,
                        discount=args.discount,
                        reference_policy=reference_policy,
                        extra_reference_policies=extra_reference_policies,
                        show_progress=args.tqdm,
                        progress_desc="Baseline opportunity",
                        env_name=args.env_name,
                    )
                )
        baseline_stats["dt_prompt"] = {
            "desired_return_mode": args.desired_return_mode,
            "desired_return": desired_return_value,
            "return_scale": args.return_scale,
            "state_scale": args.state_scale,
            "env_name": args.env_name,
            "lr_schedule": args.lr_schedule,
            "learning_rate": args.learning_rate,
            "min_learning_rate": args.min_learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "grad_clip_norm": args.grad_clip_norm,
            "prompt_stats": prompt_stats,
        }
        eval_wall_time_sec += time.perf_counter() - eval_start_time

        with open(os.path.join(args.save_dir, "baseline_eval.json"), "w", encoding="utf-8") as f:
            json.dump(baseline_stats, f, indent=2)

    eval_history = []
    loss_history = []
    best_return = -np.inf
    best_step = None
    start_step = 0

    timing_json_path = os.path.join(args.save_dir, "timing.json")
    eval_json_path = os.path.join(args.save_dir, f"{args.seed}_eval.json")
    loss_json_path = os.path.join(args.save_dir, f"{args.seed}_loss.json")
    best_checkpoint_path = os.path.join(args.save_dir, "best_checkpoint.json")

    if args.resume_checkpoint_dir is not None:
        checkpoint_state_step = load_checkpoint(
            model, optimizer, args.resume_checkpoint_dir, device
        )
        checkpoint_path_step = infer_resume_step(args.resume_checkpoint_dir)
        if args.resume_step is not None:
            if checkpoint_state_step != args.resume_step:
                raise ValueError(
                    "Resume-step mismatch: training_state.pt records "
                    f"{checkpoint_state_step}, but --resume_step is {args.resume_step}."
                )
            if checkpoint_path_step != args.resume_step:
                raise ValueError(
                    "Resume-step mismatch: checkpoint directory records "
                    f"{checkpoint_path_step}, but --resume_step is {args.resume_step}."
                )
            start_step = int(args.resume_step)
        else:
            if checkpoint_state_step != checkpoint_path_step:
                raise ValueError(
                    "Resume-step mismatch: training_state.pt records "
                    f"{checkpoint_state_step}, but checkpoint directory records "
                    f"{checkpoint_path_step}."
                )
            start_step = checkpoint_state_step

        if os.path.exists(eval_json_path):
            with open(eval_json_path, "r", encoding="utf-8") as f:
                eval_history = [row for row in json.load(f) if row["step"] <= start_step]
        if os.path.exists(loss_json_path):
            with open(loss_json_path, "r", encoding="utf-8") as f:
                loss_history = [row for row in json.load(f) if row["step"] <= start_step]
        if os.path.exists(best_checkpoint_path):
            with open(best_checkpoint_path, "r", encoding="utf-8") as f:
                best_info = json.load(f)
            best_return = float(best_info.get("best_return", -np.inf))
            best_step = best_info.get("best_step")

    if args.lr_schedule == "resume_cosine":
        if args.resume_checkpoint_dir is None:
            raise ValueError("resume_cosine requires --resume_checkpoint_dir")
        if args.restart_lr_on_resume:
            raise ValueError(
                "resume_cosine already starts a continuation schedule; do not "
                "also pass --restart_lr_on_resume"
            )
        scheduler = build_resume_cosine_scheduler(
            optimizer,
            learning_rate=args.learning_rate,
            min_learning_rate=args.min_learning_rate,
            continuation_steps=args.max_steps - start_step,
        )
    elif args.restart_lr_on_resume:
        if args.resume_checkpoint_dir is None:
            raise ValueError("--restart_lr_on_resume requires --resume_checkpoint_dir")
        continuation_steps = args.max_steps - start_step
        scheduler = restart_lr_scheduler(
            optimizer,
            learning_rate=args.learning_rate,
            lr_schedule=args.lr_schedule,
            warmup_steps=args.warmup_steps,
            continuation_steps=continuation_steps,
        )
    else:
        scheduler = build_lr_scheduler(
            optimizer,
            args.lr_schedule,
            args.warmup_steps,
            args.max_steps,
            completed_steps=start_step,
        )

    if custom_eval_steps is not None and 0 in custom_eval_steps and start_step == 0:
        eval_start_time = time.perf_counter()
        eval_stats = evaluate_dt_model_without_dropout(
            model,
            env=env,
            num_episodes=args.eval_episodes,
            desired_return=desired_return_value,
            state_scale=args.state_scale,
            return_scale=args.return_scale,
            discount=args.discount,
            reference_policy=reference_policy,
            extra_reference_policies=extra_reference_policies,
            device=device,
            show_progress=args.tqdm,
            progress_desc="Eval step 0",
            env_name=args.env_name,
            eval_seed=checkpoint_eval_seed,
            eval_batch_size=args.eval_batch_size,
            eval_env_workers=args.eval_env_workers,
            env_factory=checkpoint_eval_env_factory,
        )
        eval_wall_time_sec += time.perf_counter() - eval_start_time
        checkpoint_dir_value = checkpoint_dir(args.save_dir, 0)
        save_checkpoint(model, optimizer, checkpoint_dir_value, 0)
        current_eval = build_eval_row(0, eval_stats, checkpoint_dir_value=checkpoint_dir_value)
        current_return = current_eval["return"]
        if current_return > best_return:
            best_return = current_return
            best_step = 0
            current_eval["is_best_so_far"] = True
            best_dir = best_checkpoint_dir(args.save_dir)
            if os.path.exists(best_dir):
                shutil.rmtree(best_dir)
            shutil.copytree(checkpoint_dir_value, best_dir)
        eval_history.append(current_eval)

        with open(eval_json_path, "w", encoding="utf-8") as f:
            json.dump(eval_history, f, indent=2)

        with open(best_checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_step": best_step,
                    "best_return": best_return,
                    "best_checkpoint_dir": (
                        str(best_checkpoint_dir(args.save_dir))
                        if os.path.exists(best_checkpoint_dir(args.save_dir))
                        else None
                    ),
                },
                f,
                indent=2,
            )

    if start_step == 0:
        initial_losses = estimate_loss(
            model,
            train_trajectories,
            val_trajectories,
            args.batch_size,
            args.context_len,
            device,
            args.eval_iters,
            return_scale=args.return_scale,
            state_scale=args.state_scale,
            sampling_strategy=args.batch_sampling,
        )
        loss_history.append(
            {
                "step": 0,
                "train_loss": float(initial_losses["train"]),
                "val_loss": float(initial_losses["val"]),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        with open(loss_json_path, "w", encoding="utf-8") as f:
            json.dump(loss_history, f, indent=2)

    step_iterator = range(start_step, args.max_steps)
    if args.tqdm:
        step_iterator = tqdm.trange(start_step, args.max_steps, smoothing=0.1)

    for step in step_iterator:
        train_start_time = time.perf_counter()
        states, actions, rtg, timesteps, mask = get_batch(
            train_trajectories,
            args.batch_size,
            args.context_len,
            device,
            return_scale=args.return_scale,
            state_scale=args.state_scale,
            sampling_strategy=args.batch_sampling,
        )

        action_logits = model(states, actions, rtg, timesteps, attention_mask=mask)
        action_targets = actions.float()
        action_logits = action_logits.view(-1, action_logits.size(-1))
        action_targets = action_targets.view(-1, action_logits.size(-1))
        mask_expanded = mask.unsqueeze(-1).expand(-1, -1, action_logits.size(-1)).reshape(
            -1, action_logits.size(-1)
        )
        raw_loss = loss_fn(action_logits, action_targets)
        loss = (raw_loss * mask_expanded).sum() / mask_expanded.sum()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        train_wall_time_sec += time.perf_counter() - train_start_time

        current_step = step + 1
        if current_step % args.log_interval == 0 or current_step == 1:
            loss_history.append(
                {
                    "step": int(current_step),
                    "train_loss": float(loss.item()),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                }
            )
            with open(loss_json_path, "w", encoding="utf-8") as f:
                json.dump(loss_history, f, indent=2)

        if current_step % args.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, checkpoint_dir(args.save_dir, current_step), current_step)

        should_eval = (
            (custom_eval_steps is not None and current_step in custom_eval_steps) or
            (custom_eval_steps is None and (
                current_step % args.eval_interval == 0 or current_step == 1
            ))
        )

        if should_eval:
            eval_start_time = time.perf_counter()
            eval_stats = evaluate_dt_model_without_dropout(
                model,
                env=env,
                num_episodes=args.eval_episodes,
                desired_return=desired_return_value,
                state_scale=args.state_scale,
                return_scale=args.return_scale,
                discount=args.discount,
                reference_policy=reference_policy,
                extra_reference_policies=extra_reference_policies,
                device=device,
                show_progress=args.tqdm,
                progress_desc=f"Eval step {current_step}",
                env_name=args.env_name,
                eval_seed=checkpoint_eval_seed,
                eval_batch_size=args.eval_batch_size,
                eval_env_workers=args.eval_env_workers,
                env_factory=checkpoint_eval_env_factory,
            )
            eval_wall_time_sec += time.perf_counter() - eval_start_time

            val_losses = estimate_loss(
                model,
                train_trajectories,
                val_trajectories,
                args.batch_size,
                args.context_len,
                device,
                args.eval_iters,
                return_scale=args.return_scale,
                state_scale=args.state_scale,
                sampling_strategy=args.batch_sampling,
            )

            if loss_history and loss_history[-1]["step"] == current_step:
                loss_history[-1]["val_loss"] = float(val_losses["val"])
                loss_history[-1]["learning_rate"] = float(optimizer.param_groups[0]["lr"])
            else:
                loss_history.append(
                    {
                        "step": int(current_step),
                        "train_loss": float(loss.item()),
                        "val_loss": float(val_losses["val"]),
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    }
                )
            with open(loss_json_path, "w", encoding="utf-8") as f:
                json.dump(loss_history, f, indent=2)

            checkpoint_dir_value = checkpoint_dir(args.save_dir, current_step)
            if current_step % args.checkpoint_interval != 0:
                save_checkpoint(model, optimizer, checkpoint_dir_value, current_step)
            current_eval = build_eval_row(
                current_step,
                eval_stats,
                checkpoint_dir_value=str(checkpoint_dir_value),
            )
            current_return = current_eval["return"]
            if current_return > best_return:
                best_return = current_return
                best_step = current_step
                current_eval["is_best_so_far"] = True
                best_dir = best_checkpoint_dir(args.save_dir)
                if os.path.exists(best_dir):
                    shutil.rmtree(best_dir)
                shutil.copytree(checkpoint_dir_value, best_dir)
            eval_history.append(current_eval)
            with open(eval_json_path, "w", encoding="utf-8") as f:
                json.dump(eval_history, f, indent=2)

            with open(best_checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "best_step": best_step,
                        "best_return": best_return,
                        "best_checkpoint_dir": (
                            str(best_checkpoint_dir(args.save_dir))
                            if best_step is not None and os.path.exists(best_checkpoint_dir(args.save_dir))
                            else None
                        ),
                    },
                    f,
                    indent=2,
                )

        timing_payload = {
            "seed": args.seed,
            "start_step": start_step,
            "max_steps": args.max_steps,
            "completed_train_steps": current_step,
            "desired_return_mode": args.desired_return_mode,
            "desired_return": desired_return_value,
            "return_scale": args.return_scale,
            "state_scale": args.state_scale,
            "batch_sampling": args.batch_sampling,
            "context_len": args.context_len,
            "n_embd": args.n_embd,
            "n_head": args.n_head,
            "n_block": args.n_block,
            "eval_episodes": args.eval_episodes,
            "eval_seed": checkpoint_eval_seed,
            "eval_batch_size": args.eval_batch_size,
            "eval_env_workers": args.eval_env_workers,
            "rollout_evaluation_mode": "eval_dropout_disabled",
            "lr_schedule": args.lr_schedule,
            "learning_rate": args.learning_rate,
            "min_learning_rate": args.min_learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "grad_clip_norm": args.grad_clip_norm,
            "restart_lr_on_resume": bool(args.restart_lr_on_resume),
            "prompt_stats": prompt_stats,
            "train_wall_time_sec": train_wall_time_sec,
            "eval_wall_time_sec": eval_wall_time_sec,
            "total_wall_time_sec": time.perf_counter() - run_start_time,
            "train_steps_this_run": current_step - start_step,
            "sec_per_train_step": (
                train_wall_time_sec / (current_step - start_step)
                if current_step > start_step
                else 0.0
            ),
        }
        with open(timing_json_path, "w", encoding="utf-8") as f:
            json.dump(timing_payload, f, indent=2)

    total_steps_completed = args.max_steps
    final_timing_payload = {
        "seed": args.seed,
        "start_step": start_step,
        "max_steps": args.max_steps,
        "completed_train_steps": total_steps_completed,
        "desired_return_mode": args.desired_return_mode,
        "desired_return": desired_return_value,
        "return_scale": args.return_scale,
        "state_scale": args.state_scale,
        "batch_sampling": args.batch_sampling,
        "context_len": args.context_len,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_block": args.n_block,
        "eval_episodes": args.eval_episodes,
        "eval_seed": checkpoint_eval_seed,
        "eval_batch_size": args.eval_batch_size,
        "eval_env_workers": args.eval_env_workers,
        "rollout_evaluation_mode": "eval_dropout_disabled",
        "lr_schedule": args.lr_schedule,
        "learning_rate": args.learning_rate,
        "min_learning_rate": args.min_learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "grad_clip_norm": args.grad_clip_norm,
        "restart_lr_on_resume": bool(args.restart_lr_on_resume),
        "prompt_stats": prompt_stats,
        "train_wall_time_sec": train_wall_time_sec,
        "eval_wall_time_sec": eval_wall_time_sec,
        "total_wall_time_sec": time.perf_counter() - run_start_time,
        "train_steps_this_run": total_steps_completed - start_step,
        "sec_per_train_step": (
            train_wall_time_sec / (total_steps_completed - start_step)
            if total_steps_completed > start_step
            else 0.0
        ),
    }
    with open(timing_json_path, "w", encoding="utf-8") as f:
        json.dump(final_timing_payload, f, indent=2)


if __name__ == "__main__":
    main()
