import json
import os
import re
import shutil
import time

import numpy as np
import tqdm

from custom_dataset import CustomTrajectoryDataset
from custom_env import (
    DEFAULT_ENV_NAME,
    MachineMaintenanceEnv,
    random_viable_action,
    threshold_policy,
)
from evaluation import evaluate, evaluate_policy_fn, load_reference_policy

from td3bc_machine import TD3BCAgent, TD3BCConfig


class NoOpSummaryWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def add_histogram(self, *args, **kwargs):
        pass

    def flush(self):
        pass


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


def build_eval_row(step: int, eval_stats, checkpoint_dir_value=None):
    row = {
        "step": int(step),
        "return": float(eval_stats["discounted_return"]),
        "return_std": float(eval_stats.get("discounted_return_std", np.nan)),
        "undiscounted_return": float(eval_stats["return"]),
        "undiscounted_return_std": float(eval_stats.get("return_std", np.nan)),
        "length": float(eval_stats["length"]),
        "length_std": float(eval_stats.get("length_std", np.nan)),
        "cost": float(eval_stats.get("discounted_cost", np.nan)),
        "cost_std": float(eval_stats.get("discounted_cost_std", np.nan)),
        "undiscounted_cost": float(eval_stats.get("cost", np.nan)),
        "undiscounted_cost_std": float(eval_stats.get("cost_std", np.nan)),
        "action_ones_per_step": float(eval_stats.get("action_ones_per_step", np.nan)),
        "action_ones_per_step_std": float(eval_stats.get("action_ones_per_step_std", np.nan)),
        "action_activation_rate": float(eval_stats.get("action_activation_rate", np.nan)),
        "action_activation_rate_std": float(eval_stats.get("action_activation_rate_std", np.nan)),
        "corrections": float(eval_stats.get("corrections", np.nan)),
        "corrections_std": float(eval_stats.get("corrections_std", np.nan)),
        "raw_invalid_action_count": float(
            eval_stats.get("raw_invalid_action_count",
                           eval_stats.get("corrections", np.nan))),
        "raw_invalid_action_count_std": float(
            eval_stats.get("raw_invalid_action_count_std",
                           eval_stats.get("corrections_std", np.nan))),
        "raw_invalid_action_rate": float(eval_stats.get("raw_invalid_action_rate", np.nan)),
        "raw_invalid_action_rate_std": float(
            eval_stats.get("raw_invalid_action_rate_std", np.nan)),
        "full_match_pct": float(eval_stats.get("full_match_pct", np.nan)),
        "full_match_pct_std": float(eval_stats.get("full_match_pct_std", np.nan)),
        "projected_full_match_pct": float(
            eval_stats.get("projected_full_match_pct",
                           eval_stats.get("full_match_pct", np.nan))),
        "projected_full_match_pct_std": float(
            eval_stats.get("projected_full_match_pct_std",
                           eval_stats.get("full_match_pct_std", np.nan))),
        "raw_full_match_pct": float(eval_stats.get("raw_full_match_pct", np.nan)),
        "raw_full_match_pct_std": float(eval_stats.get("raw_full_match_pct_std", np.nan)),
        "match_distribution": eval_stats.get("match_distribution"),
        "projected_match_distribution": eval_stats.get(
            "projected_match_distribution",
            eval_stats.get("match_distribution")),
        "raw_match_distribution": eval_stats.get("raw_match_distribution"),
        "checkpoint_dir": checkpoint_dir_value,
        "is_best_so_far": False,
    }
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


def parse_hidden_dims(raw: str):
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def parse_eval_steps(raw: str):
    if raw is None:
        return None
    return {int(item.strip()) for item in raw.split(",") if item.strip()}


def load_extra_reference_policies(policy_paths):
    extra_reference_policies = {}
    for policy_path in policy_paths or []:
        if not policy_path:
            continue
        policy = load_reference_policy(policy_path)
        if isinstance(policy, dict) and policy.get("policy_type") == "component_threshold":
            label = f"t{int(policy.get('threshold', 2))}"
        else:
            label = os.path.splitext(os.path.basename(policy_path))[0]
        extra_reference_policies[label] = policy
    return extra_reference_policies


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Train an offline TD3+BC baseline for the machine-maintenance benchmark.")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./runs/td3bc_machine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_machines", type=int, default=25)
    parser.add_argument("--env_name", type=str, default=DEFAULT_ENV_NAME)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument("--eval_interval", type=int, default=5000)
    parser.add_argument("--checkpoint_interval", type=int, default=5000)
    parser.add_argument("--eval_steps", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_steps", type=int, default=100000)
    parser.add_argument("--tqdm", action="store_true")
    parser.add_argument("--reward_is_negative_cost", action="store_true", default=True)
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--policy_noise", type=float, default=0.2)
    parser.add_argument("--noise_clip", type=float, default=0.5)
    parser.add_argument("--policy_freq", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=2.5)
    parser.add_argument("--hidden_dims", type=str, default="256,256")
    parser.add_argument(
        "--action_representation",
        choices=("zero_one", "signed"),
        default="zero_one",
        help=(
            "Actor/critic action coordinates. 'signed' maps binary dataset actions "
            "from {0,1} to {-1,+1} and uses a tanh actor."
        ),
    )
    parser.add_argument("--normalize_states", action="store_true")
    parser.add_argument("--state_norm_eps", type=float, default=1e-3)
    parser.add_argument("--policy_path", type=str, default=None)
    parser.add_argument("--extra_policy_paths", type=str, default=None)
    parser.add_argument("--resume_checkpoint_dir", type=str, default=None)
    parser.add_argument("--resume_step", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--run_baseline_eval", action="store_true", default=True)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    summary_writer = NoOpSummaryWriter()

    run_start_time = time.perf_counter()
    train_wall_time_sec = 0.0
    eval_wall_time_sec = 0.0
    hidden_dims = parse_hidden_dims(args.hidden_dims)
    custom_eval_steps = parse_eval_steps(args.eval_steps)

    env = MachineMaintenanceEnv(
        num_machines=args.num_machines,
        horizon=args.horizon,
        reward_is_negative_cost=args.reward_is_negative_cost,
        seed=args.seed,
        env_name=args.env_name)
    env.seed(args.seed)
    env.action_space.seed(args.seed)
    env.observation_space.seed(args.seed)

    dataset = CustomTrajectoryDataset(
        trajectory_path=args.dataset_path,
        reward_is_negative_cost=args.reward_is_negative_cost)

    state_mean = None
    state_std = None
    if args.normalize_states:
        if args.state_norm_eps <= 0.0:
            raise ValueError("state_norm_eps must be positive")
        state_mean = dataset.observations.mean(axis=0, dtype=np.float64).astype(np.float32)
        state_std = (
            dataset.observations.std(axis=0, dtype=np.float64).astype(np.float32)
            + float(args.state_norm_eps)
        )
        np.savez(
            os.path.join(args.save_dir, "state_normalization.npz"),
            mean=state_mean,
            std=state_std,
            eps=np.asarray(args.state_norm_eps, dtype=np.float32),
        )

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
            reward_is_negative_cost=args.reward_is_negative_cost,
            seed=args.seed,
            env_name=args.env_name)
        baseline_threshold_env = MachineMaintenanceEnv(
            num_machines=args.num_machines,
            horizon=args.horizon,
            reward_is_negative_cost=args.reward_is_negative_cost,
            seed=args.seed,
            env_name=args.env_name)

        eval_start_time = time.perf_counter()
        baseline_stats["random_viable"] = evaluate_policy_fn(
            lambda obs: random_viable_action(
                obs, rng=baseline_random_env._rng, env_name=args.env_name),
            baseline_random_env,
            args.eval_episodes,
            discount=args.discount,
            reference_policy=reference_policy,
            extra_reference_policies=extra_reference_policies,
            env_name=args.env_name)
        baseline_stats["threshold"] = evaluate_policy_fn(
            lambda obs: threshold_policy(obs, env_name=args.env_name),
            baseline_threshold_env,
            args.eval_episodes,
            discount=args.discount,
            reference_policy=reference_policy,
            extra_reference_policies=extra_reference_policies,
            env_name=args.env_name)

        eval_wall_time_sec += time.perf_counter() - eval_start_time

        with open(os.path.join(args.save_dir, "baseline_eval.json"), "w", encoding="utf-8") as f:
            json.dump(baseline_stats, f, indent=2)

    config = TD3BCConfig(
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        discount=args.discount,
        tau=args.tau,
        policy_noise=args.policy_noise,
        noise_clip=args.noise_clip,
        policy_freq=args.policy_freq,
        alpha=args.alpha,
        hidden_dims=hidden_dims,
        device=args.device,
        action_representation=args.action_representation,
        state_mean=state_mean,
        state_std=state_std)

    agent = TD3BCAgent(
        seed=args.seed,
        observations=env.observation_space.sample()[np.newaxis],
        actions=env.action_space.sample()[np.newaxis].astype(np.float32),
        config=config)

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
        agent.load(args.resume_checkpoint_dir)
        start_step = (
            args.resume_step if args.resume_step is not None
            else infer_resume_step(args.resume_checkpoint_dir))

        if os.path.exists(eval_json_path):
            with open(eval_json_path, "r", encoding="utf-8") as f:
                eval_history = json.load(f)
            eval_history = [item for item in eval_history if item["step"] <= start_step]
        if os.path.exists(loss_json_path):
            with open(loss_json_path, "r", encoding="utf-8") as f:
                loss_history = json.load(f)
            loss_history = [item for item in loss_history if item["step"] <= start_step]
        if os.path.exists(best_checkpoint_path):
            with open(best_checkpoint_path, "r", encoding="utf-8") as f:
                best_info = json.load(f)
            best_return = float(best_info.get("best_return", -np.inf))
            best_step = best_info.get("best_step")

    if custom_eval_steps is not None and 0 in custom_eval_steps and start_step == 0:
        eval_start_time = time.perf_counter()
        eval_stats = evaluate(
            agent,
            env,
            args.eval_episodes,
            discount=args.discount,
            reference_policy=reference_policy,
            extra_reference_policies=extra_reference_policies,
            env_name=args.env_name)
        eval_wall_time_sec += time.perf_counter() - eval_start_time
        checkpoint_dir_value = checkpoint_dir(args.save_dir, 0)
        agent.save(checkpoint_dir_value)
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
        np.savetxt(os.path.join(args.save_dir, f"{args.seed}.txt"),
                   np.asarray([(item["step"], item["return"]) for item in eval_history],
                              dtype=np.float64),
                   fmt=["%d", "%.6f"])
        with open(eval_json_path, "w", encoding="utf-8") as f:
            json.dump(eval_history, f, indent=2)
        with open(best_checkpoint_path, "w", encoding="utf-8") as f:
            json.dump({
                "best_step": best_step,
                "best_return": best_return,
                "best_checkpoint_dir": (
                    best_checkpoint_dir(args.save_dir)
                    if os.path.exists(best_checkpoint_dir(args.save_dir))
                    else None),
            }, f, indent=2)

    iterator = range(start_step + 1, args.max_steps + 1)
    for step in tqdm.tqdm(iterator, smoothing=0.1, disable=not args.tqdm):
        train_step_start = time.perf_counter()
        batch = dataset.sample(args.batch_size)
        update_info = agent.update(batch)
        train_wall_time_sec += time.perf_counter() - train_step_start

        if step % args.log_interval == 0:
            loss_entry = {"step": int(step)}
            for key, value in update_info.items():
                loss_entry[key] = float(value)
            loss_history.append(loss_entry)
            with open(loss_json_path, "w", encoding="utf-8") as f:
                json.dump(loss_history, f, indent=2)

        should_eval = (
            step in custom_eval_steps if custom_eval_steps is not None
            else step % args.eval_interval == 0)
        if should_eval:
            eval_start_time = time.perf_counter()
            eval_stats = evaluate(
                agent,
                env,
                args.eval_episodes,
                discount=args.discount,
                reference_policy=reference_policy,
                extra_reference_policies=extra_reference_policies,
                env_name=args.env_name)

            eval_wall_time_sec += time.perf_counter() - eval_start_time

            checkpoint_dir_value = checkpoint_dir(args.save_dir, step)
            agent.save(checkpoint_dir_value)

            current_eval = build_eval_row(
                step, eval_stats, checkpoint_dir_value=checkpoint_dir_value)
            current_return = current_eval["return"]

            if current_return > best_return:
                best_return = current_return
                best_step = step
                current_eval["is_best_so_far"] = True
                best_dir = best_checkpoint_dir(args.save_dir)
                if os.path.exists(best_dir):
                    shutil.rmtree(best_dir)
                shutil.copytree(checkpoint_dir_value, best_dir)

            eval_history.append(current_eval)
            np.savetxt(os.path.join(args.save_dir, f"{args.seed}.txt"),
                       np.asarray([(item["step"], item["return"]) for item in eval_history],
                                  dtype=np.float64),
                       fmt=["%d", "%.6f"])
            with open(eval_json_path, "w", encoding="utf-8") as f:
                json.dump(eval_history, f, indent=2)
            with open(best_checkpoint_path, "w", encoding="utf-8") as f:
                json.dump({
                        "best_step": best_step,
                        "best_return": best_return,
                        "best_checkpoint_dir": (
                        best_checkpoint_dir(args.save_dir)
                        if best_step is not None and
                        os.path.exists(best_checkpoint_dir(args.save_dir))
                        else None),
                }, f, indent=2)

    total_wall_time_sec = time.perf_counter() - run_start_time
    completed_train_steps = max(0, args.max_steps - start_step)
    timing_payload = {
        "seed": int(args.seed),
        "start_step": int(start_step),
        "max_steps": int(args.max_steps),
        "completed_train_steps": int(completed_train_steps),
        "train_wall_time_sec": float(train_wall_time_sec),
        "eval_wall_time_sec": float(eval_wall_time_sec),
        "total_wall_time_sec": float(total_wall_time_sec),
        "sec_per_train_step": float(train_wall_time_sec / completed_train_steps) if completed_train_steps > 0 else float('nan'),
        "normalize_states": bool(args.normalize_states),
        "state_norm_eps": float(args.state_norm_eps),
        "action_representation": args.action_representation,
    }
    with open(timing_json_path, "w", encoding="utf-8") as f:
        json.dump(timing_payload, f, indent=2)

    summary_writer.flush()


if __name__ == "__main__":
    main()
