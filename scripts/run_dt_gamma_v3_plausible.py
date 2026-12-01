from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from maintenance_dt.dataset import compute_prompt_statistics, compute_rtg  # noqa: E402
from maintenance_dt.environment import (  # noqa: E402
    get_env_spec,
    opportunity_threshold_policy,
    sample_initial_observation,
    serializable_environment_spec,
    take_step,
    threshold_policy,
)


ENV_NAME = "gamma_v3_cs500"
EXPECTED_SETUP_COST = 500.0
EXPECTED_NUM_MACHINES = 20
SINGLE_MACHINE_SETUP_COST = 25.0
SINGLE_MACHINE_OPTIMAL_THRESHOLD = 6
SOURCES = ("t7", "t8", "t7_o5", "t8_o5", "t8_o6")
REFERENCE_SOURCES = ("t9_o4",)


def run(command: list[str], repo_root: Path) -> None:
    print("[CMD]", " ".join(command), flush=True)
    subprocess.run(command, cwd=repo_root, check=True)


def archive_pre_continuation_results(
    output_root: Path,
    seeds: list[str],
    resume_step: int,
    reeval_episodes: int,
) -> None:
    archive_root = output_root / "continuation_archive" / f"before_step_{resume_step:07d}"
    files = [(output_root / "summary_multiseed.json", archive_root / "summary_multiseed.json")]
    for seed in seeds:
        run_dir = output_root / f"seed_{seed}"
        seed_archive = archive_root / f"seed_{seed}"
        for name in (
            "selected_checkpoint.json",
            f"selected_checkpoint_eval_{reeval_episodes}.json",
            "timing.json",
        ):
            files.append((run_dir / name, seed_archive / name))
    for source, destination in files:
        if source.exists() and not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            print(f"[ARCHIVE] {destination}", flush=True)


def action_for_source(state: np.ndarray, source: str) -> np.ndarray:
    if source == "t7":
        return threshold_policy(state, threshold=7, env_name=ENV_NAME)
    if source == "t8":
        return threshold_policy(state, threshold=8, env_name=ENV_NAME)
    trigger, opportunity = (int(part) for part in source[1:].split("_o"))
    return opportunity_threshold_policy(
        state, trigger=trigger, opportunity_threshold=opportunity, env_name=ENV_NAME
    )


def create_dataset(args: argparse.Namespace, dataset_path: Path, metadata_path: Path) -> dict:
    if args.num_episodes % len(SOURCES):
        raise ValueError(f"num_episodes must be divisible by {len(SOURCES)}")
    schedule = list(SOURCES) * (args.num_episodes // len(SOURCES))
    random.Random(args.dataset_seed).shuffle(schedule)
    rng = np.random.RandomState(args.dataset_seed)
    trajectories = []
    counts: Counter[str] = Counter()
    state4_decisions = 0
    state4_maintenance = 0
    t9_o4_critical_contexts = 0

    for index, source in enumerate(schedule):
        counts[source] += 1
        state = sample_initial_observation(args.num_machines, rng, ENV_NAME)
        states, actions, costs, rewards = [], [], [], []
        for _ in range(args.horizon):
            action = action_for_source(state, source)
            component_states = np.asarray(state, dtype=np.int32)
            component_actions = np.asarray(action, dtype=np.int32)
            state4_decisions += int(np.sum(component_states == 4))
            state4_maintenance += int(np.sum((component_states == 4) & (component_actions == 1)))
            t9_o4_critical_contexts += int(
                component_states.max() == 9 and np.any(component_states == 4)
            )
            next_state, cost = take_step(state, action, rng, ENV_NAME)
            states.append(component_states.tolist())
            actions.append(component_actions.tolist())
            costs.append(float(cost))
            rewards.append(float(-cost))
            state = next_state
        trajectories.append({
            "index": [index + 1] * args.horizon,
            "states": states,
            "actions": actions,
            "costs": costs,
            "rewards": rewards,
            "rtg": compute_rtg(rewards, args.discount).tolist(),
            "behavior_source": source,
            "reward_definition": "negative_cost",
        })

    if state4_maintenance:
        raise AssertionError("The source dataset unexpectedly contains maintenance at state 4")
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("wb") as handle:
        pickle.dump(trajectories, handle, protocol=pickle.HIGHEST_PROTOCOL)
    prompt_stats = compute_prompt_statistics(trajectories)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "study": f"{ENV_NAME}_plausible_policy_pilot",
        "dataset_path": str(dataset_path.resolve()),
        "num_machines": args.num_machines,
        "num_episodes": args.num_episodes,
        "horizon": args.horizon,
        "discount": args.discount,
        "dataset_seed": args.dataset_seed,
        "behavior_counts": dict(counts),
        "excluded_from_training": ["random", "trigger_9", "maintenance_below_state_5"],
        "single_machine_anchor": {
            "setup_cost": SINGLE_MACHINE_SETUP_COST,
            "infinite_horizon_optimal_threshold": SINGLE_MACHINE_OPTIMAL_THRESHOLD,
        },
        "state4_decision_count": state4_decisions,
        "state4_maintenance_count": state4_maintenance,
        "t9_o4_critical_context_count": t9_o4_critical_contexts,
        "prompt_statistics": prompt_stats,
        "recommended_dt_target": prompt_stats["p90"],
        "environment": serializable_environment_spec(ENV_NAME),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[DATASET] {dataset_path}", flush=True)
    return metadata


def ensure_dataset(args: argparse.Namespace, repo_root: Path) -> tuple[Path, dict]:
    dataset_dir = (
        repo_root / f"datasets_{ENV_NAME}" / f"M{args.num_machines}"
        / f"plausible_mix_{args.num_episodes}"
    )
    dataset_path = (
        dataset_dir
        / f"traj_{ENV_NAME}_M{args.num_machines}_plausible_{args.num_episodes}.pkl"
    )
    metadata_path = dataset_dir / "dataset_metadata.json"
    if dataset_path.exists() != metadata_path.exists():
        raise FileNotFoundError("Dataset and metadata must both exist, or neither exist")
    if not dataset_path.exists():
        return dataset_path, create_dataset(args, dataset_path, metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "num_machines": args.num_machines,
        "num_episodes": args.num_episodes,
        "horizon": args.horizon,
        "discount": args.discount,
        "dataset_seed": args.dataset_seed,
        "state4_maintenance_count": 0,
        "environment": serializable_environment_spec(ENV_NAME),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Existing dataset has different {key}; use a new dataset directory")
    expected_counts = {source: args.num_episodes // len(SOURCES) for source in SOURCES}
    if metadata.get("behavior_counts") != expected_counts:
        raise ValueError("Existing dataset has a different behavior-policy mixture")
    print(f"[DATASET] Reusing {dataset_path}", flush=True)
    return dataset_path, metadata


def write_policy(path: Path, source: str, num_machines: int) -> None:
    if "_o" in source:
        trigger, opportunity = (int(part) for part in source[1:].split("_o"))
        payload = {
            "policy_type": "opportunity_two_threshold",
            "trigger": trigger,
            "opportunity_threshold": opportunity,
            "env_name": ENV_NAME,
            "num_machines": num_machines,
        }
    else:
        payload = {
            "policy_type": "component_threshold",
            "threshold": int(source[1:]),
            "env_name": ENV_NAME,
            "num_machines": num_machines,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def prepare(args: argparse.Namespace, repo_root: Path) -> Path:
    dataset_path, metadata = ensure_dataset(args, repo_root)
    policy_dir = repo_root / "policies"
    policy_paths = {}
    for source in (*SOURCES, *REFERENCE_SOURCES):
        path = policy_dir / f"M{args.num_machines}_{ENV_NAME}_{source}.pkl"
        write_policy(path, source, args.num_machines)
        policy_paths[source] = path
    primary_label = "t8_o5"
    extra_labels = [
        source
        for source in (*SOURCES, *REFERENCE_SOURCES)
        if source != primary_label
    ]
    config = {
        "dataset_path": str(dataset_path),
        "policy_path": str(policy_paths[primary_label]),
        "extra_policy_paths": ",".join(
            str(policy_paths[source]) for source in extra_labels
        ),
        "env_name": ENV_NAME,
        "num_machines": args.num_machines,
        "horizon": args.horizon,
        "discount": args.discount,
        "max_steps": args.max_steps,
        "eval_interval": args.eval_interval,
        "checkpoint_interval": args.eval_interval,
        "log_interval": 100,
        "eval_episodes": args.eval_episodes,
        "batch_size": 128,
        "learning_rate": args.learning_rate,
        "lr_schedule": "warmup_cosine",
        "warmup_steps": args.warmup_steps,
        "grad_clip_norm": 1.0,
        "n_embd": 256,
        "n_head": 8,
        "n_block": 8,
        "context_len": 64,
        "dropout": 0.1,
        "desired_return_mode": "fixed",
        "desired_return": float(metadata["recommended_dt_target"]),
        "return_scale": 100.0 * args.num_machines,
        "state_scale": 9.0,
        "diagnostic_state": 4,
        "eval_iters": 50,
        "device": args.device,
    }
    if args.resume_from_step is not None:
        seeds = [item.strip() for item in args.seeds.split(",") if item.strip()]
        if len(seeds) != 1:
            raise ValueError("Continuation currently requires exactly one seed")
        checkpoint_dir = (
            repo_root
            / "Seed runs"
            / ENV_NAME
            / f"M{args.num_machines}"
            / "plausible_mix_dt"
            / f"seed_{seeds[0]}" / "checkpoints"
            / f"step_{args.resume_from_step:07d}"
        )
        if not (checkpoint_dir / "model.pt").exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_dir}")
        config.update({
            "resume_checkpoint_dir": str(checkpoint_dir),
            "resume_step": int(args.resume_from_step),
            "restart_lr_on_resume": True,
        })
    config_path = (
        repo_root
        / "configs"
        / "generated"
        / f"M{args.num_machines}_{ENV_NAME}_dt.json"
    )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[CONFIG] {config_path}", flush=True)
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Run the M{EXPECTED_NUM_MACHINES} {ENV_NAME} plausible-policy DT study"
    )
    parser.add_argument("--num_machines", type=int, default=EXPECTED_NUM_MACHINES)
    parser.add_argument("--num_episodes", type=int, default=20000)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--dataset_seed", type=int, default=42)
    parser.add_argument("--seeds", default="123")
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--resume_from_step", type=int)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--eval_episodes", type=int, default=25)
    parser.add_argument("--reeval_episodes", type=int, default=200)
    parser.add_argument("--reeval_seed", type=int, default=20000)
    parser.add_argument("--selection_start_step", type=int, default=6000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--tqdm", action="store_true")
    args = parser.parse_args()
    if args.num_machines != EXPECTED_NUM_MACHINES:
        raise ValueError(
            f"This setup-cost-{EXPECTED_SETUP_COST:g} study is defined for "
            f"M{EXPECTED_NUM_MACHINES} only"
        )
    if not 0.0 < args.discount <= 1.0:
        raise ValueError("discount must be in (0, 1]")
    if args.horizon < 1 or args.num_episodes < 1:
        raise ValueError("horizon and num_episodes must be positive")
    if args.selection_start_step > args.max_steps:
        raise ValueError("selection_start_step cannot exceed max_steps")
    if args.resume_from_step is not None:
        if args.resume_from_step >= args.max_steps:
            raise ValueError("resume_from_step must be smaller than max_steps")
        args.selection_start_step = max(
            args.selection_start_step, args.resume_from_step
        )
    if float(get_env_spec(ENV_NAME)["cs"]) != EXPECTED_SETUP_COST:
        raise AssertionError(
            f"The experiment environment must have setup cost {EXPECTED_SETUP_COST:g}"
        )

    repo_root = Path(__file__).resolve().parent.parent
    config_path = prepare(args, repo_root)
    if args.prepare_only:
        return
    output_root = (
        repo_root
        / "Seed runs"
        / ENV_NAME
        / f"M{args.num_machines}"
        / "plausible_mix_dt"
    )
    if args.resume_from_step is not None:
        seeds = [item.strip() for item in args.seeds.split(",") if item.strip()]
        archive_pre_continuation_results(
            output_root,
            seeds=seeds,
            resume_step=args.resume_from_step,
            reeval_episodes=args.reeval_episodes,
        )
    command = [
        sys.executable,
        str(repo_root / "scripts" / "run_dt_multiseed_pipeline.py"),
        "--config", str(config_path),
        "--output_root", str(output_root),
        "--seeds", args.seeds,
        "--selection_start_step", str(args.selection_start_step),
        "--reeval_episodes", str(args.reeval_episodes),
        "--reeval_seed", str(args.reeval_seed),
    ]
    if args.skip_train:
        command.append("--skip_train")
    if args.tqdm:
        command.append("--tqdm")
    run(command, repo_root)
    print(f"[SUMMARY] {output_root / 'summary_multiseed.json'}", flush=True)


if __name__ == "__main__":
    main()
