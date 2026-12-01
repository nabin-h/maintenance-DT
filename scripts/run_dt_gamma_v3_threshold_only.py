from __future__ import annotations

import argparse
import json
import pickle
import random
import statistics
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
SOURCES = ("t5", "t6", "t7", "t8", "t9")
TARGET_POLICY = (8, 5)
GROUPING_REFERENCES = ((7, 5), (8, 5), (8, 6), (9, 4))


def run(command: list[str], repo_root: Path) -> None:
    print("[CMD]", " ".join(command), flush=True)
    subprocess.run(command, cwd=repo_root, check=True)


def parse_seeds(text: str) -> list[int]:
    seeds = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one training seed is required.")
    return seeds


def parse_percentiles(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 0.0 or value > 100.0 for value in values):
        raise ValueError("BC percentiles must be in (0, 100].")
    return values


def percentile_tag(percentile: float) -> str:
    return f"p{percentile:g}".replace(".", "p")


def build_schedule(num_episodes: int, seed: int) -> list[str]:
    if num_episodes < len(SOURCES) or num_episodes % len(SOURCES):
        raise ValueError(
            f"num_episodes must be divisible by {len(SOURCES)} and at least {len(SOURCES)}."
        )
    schedule = list(SOURCES) * (num_episodes // len(SOURCES))
    random.Random(seed).shuffle(schedule)
    return schedule


def action_for_source(state: np.ndarray, source: str) -> np.ndarray:
    if source not in SOURCES:
        raise ValueError(f"Unknown source policy: {source}")
    return threshold_policy(state, threshold=int(source[1:]), env_name=ENV_NAME)


def critical_context_coverage(trajectories: list[dict]) -> dict[str, object]:
    by_source: dict[str, dict[str, int | float | None]] = {}
    for trajectory in trajectories:
        source = str(trajectory["behavior_source"])
        counts = by_source.setdefault(
            source,
            {"context_count": 0, "target_action_match_count": 0},
        )
        states = np.asarray(trajectory["states"], dtype=np.int32)
        actions = np.asarray(trajectory["actions"], dtype=np.int32)
        critical = (states.max(axis=1) == TARGET_POLICY[0]) & np.any(
            states == TARGET_POLICY[1], axis=1
        )
        target_actions = (states >= TARGET_POLICY[1]).astype(np.int32)
        counts["context_count"] = int(counts["context_count"]) + int(critical.sum())
        counts["target_action_match_count"] = int(
            counts["target_action_match_count"]
        ) + int(np.sum(critical & np.all(actions == target_actions, axis=1)))

    for counts in by_source.values():
        denominator = int(counts["context_count"])
        counts["target_action_match_rate"] = (
            float(int(counts["target_action_match_count"]) / denominator)
            if denominator
            else None
        )
    return {
        "definition": "maximum component state is 8 and at least one component is in state 5",
        "target_action": "t8-o5 maintains every component in state 5 or higher",
        "by_behavior_source": by_source,
    }


def dataset_paths(repo_root: Path, num_machines: int, num_episodes: int) -> tuple[Path, Path]:
    directory = (
        repo_root
        / f"datasets_{ENV_NAME}_threshold_only"
        / f"M{num_machines}"
        / "t5_to_t9_equal"
    )
    return (
        directory / f"traj_{ENV_NAME}_M{num_machines}_threshold_only_{num_episodes}.pkl",
        directory / "dataset_metadata.json",
    )


def create_dataset(
    args: argparse.Namespace,
    dataset_path: Path,
    metadata_path: Path,
) -> dict:
    schedule = build_schedule(args.num_episodes, args.dataset_seed)
    rng = np.random.RandomState(args.dataset_seed)
    trajectories = []
    counts: Counter[str] = Counter()

    for index, source in enumerate(schedule):
        counts[source] += 1
        state = sample_initial_observation(args.num_machines, rng, ENV_NAME)
        states, actions, costs, rewards = [], [], [], []
        for _ in range(args.horizon):
            action = action_for_source(state, source)
            next_state, cost = take_step(state, action, rng, ENV_NAME)
            states.append(np.asarray(state, dtype=np.int32).tolist())
            actions.append(np.asarray(action, dtype=np.int32).tolist())
            costs.append(float(cost))
            rewards.append(float(-cost))
            state = next_state
        trajectories.append(
            {
                "index": [index + 1] * args.horizon,
                "states": states,
                "actions": actions,
                "costs": costs,
                "rewards": rewards,
                "rtg": compute_rtg(rewards, args.discount).tolist(),
                "behavior_source": source,
                "reward_definition": "negative_cost",
            }
        )

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("wb") as handle:
        pickle.dump(trajectories, handle, protocol=pickle.HIGHEST_PROTOCOL)

    prompt_statistics = compute_prompt_statistics(trajectories)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "study": f"{ENV_NAME}_threshold_only_generalization",
        "dataset_path": str(dataset_path.resolve()),
        "num_machines": args.num_machines,
        "num_episodes": args.num_episodes,
        "horizon": args.horizon,
        "discount": args.discount,
        "dataset_seed": args.dataset_seed,
        "behavior_counts": dict(counts),
        "source_policies": list(SOURCES),
        "source_policy_type": "component_threshold_only",
        "grouping_policy_trajectory_count": 0,
        "target_grouping_policy": "t8_o5",
        "single_machine_anchor": {
            "setup_cost": SINGLE_MACHINE_SETUP_COST,
            "infinite_horizon_optimal_threshold": SINGLE_MACHINE_OPTIMAL_THRESHOLD,
        },
        "critical_context_coverage": critical_context_coverage(trajectories),
        "reward_definition": "reward = -cost",
        "rtg_definition": "G_t = reward_t + discount * G_(t+1)",
        "prompt_statistics": prompt_statistics,
        "recommended_dt_target": prompt_statistics["p90"],
        "environment": serializable_environment_spec(ENV_NAME),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[DATASET] {dataset_path}", flush=True)
    return metadata


def ensure_dataset(args: argparse.Namespace, repo_root: Path) -> tuple[Path, dict]:
    dataset_path, metadata_path = dataset_paths(
        repo_root, args.num_machines, args.num_episodes
    )
    if dataset_path.exists() != metadata_path.exists():
        raise FileNotFoundError("Dataset and metadata must both exist, or neither exist.")
    if not dataset_path.exists():
        return dataset_path, create_dataset(args, dataset_path, metadata_path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "num_machines": args.num_machines,
        "num_episodes": args.num_episodes,
        "horizon": args.horizon,
        "discount": args.discount,
        "dataset_seed": args.dataset_seed,
        "grouping_policy_trajectory_count": 0,
        "environment": serializable_environment_spec(ENV_NAME),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Existing dataset has different {key}; use a new dataset path.")
    expected_counts = {source: args.num_episodes // len(SOURCES) for source in SOURCES}
    if metadata.get("behavior_counts") != expected_counts:
        raise ValueError("Existing dataset has a different threshold-policy mixture.")
    print(f"[DATASET] Reusing {dataset_path}", flush=True)
    return dataset_path, metadata


def write_policy(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def prepare(args: argparse.Namespace, repo_root: Path) -> tuple[Path, dict[str, Path]]:
    dataset_path, metadata = ensure_dataset(args, repo_root)
    policy_dir = repo_root / "policies"
    policy_paths: dict[str, Path] = {}

    for source in SOURCES:
        threshold = int(source[1:])
        path = policy_dir / f"M{args.num_machines}_{ENV_NAME}_{source}.pkl"
        write_policy(
            path,
            {
                "policy_type": "component_threshold",
                "threshold": threshold,
                "env_name": ENV_NAME,
                "num_machines": args.num_machines,
            },
        )
        policy_paths[source] = path

    for trigger, opportunity in GROUPING_REFERENCES:
        label = f"t{trigger}_o{opportunity}"
        path = policy_dir / f"M{args.num_machines}_{ENV_NAME}_{label}.pkl"
        write_policy(
            path,
            {
                "policy_type": "opportunity_two_threshold",
                "trigger": trigger,
                "opportunity_threshold": opportunity,
                "env_name": ENV_NAME,
                "num_machines": args.num_machines,
            },
        )
        policy_paths[label] = path

    primary_label = "t8_o5"
    grouping_labels = [
        f"t{trigger}_o{opportunity}"
        for trigger, opportunity in GROUPING_REFERENCES
    ]
    extra_labels = [
        *SOURCES,
        *(label for label in grouping_labels if label != primary_label),
    ]
    config = {
        "dataset_path": str(dataset_path),
        "policy_path": str(policy_paths[primary_label]),
        "extra_policy_paths": ",".join(str(policy_paths[label]) for label in extra_labels),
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
        "diagnostic_state": 5,
        "eval_iters": 50,
        "device": args.device,
    }
    config_path = (
        repo_root
        / "configs"
        / "generated"
        / f"M{args.num_machines}_{ENV_NAME}_threshold_only_dt.json"
    )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[CONFIG] {config_path}", flush=True)
    return config_path, policy_paths


def mean_and_sample_std(values: list[float]) -> tuple[float, float]:
    return (
        float(statistics.mean(values)),
        float(statistics.stdev(values)) if len(values) > 1 else 0.0,
    )


def summarize(
    output_root: Path,
    seeds: list[int],
    reeval_episodes: int,
    bc_percentiles: list[float],
) -> Path:
    per_seed = []
    for seed in seeds:
        dt_path = output_root / "dt" / f"seed_{seed}" / f"selected_checkpoint_eval_{reeval_episodes}.json"
        dt = json.loads(dt_path.read_text(encoding="utf-8"))
        row: dict[str, object] = {
            "seed": seed,
            "dt_discounted_cost": float(dt["discounted_cost"]),
            "dt_episode_cost_std": float(dt["discounted_cost_std"]),
            "dt_corrections": float(dt["corrections"]),
            "dt_raw_critical_t8_o5_match_pct": dt.get(
                "raw_critical_full_match_pct_t8_o5"
            ),
            "dt_projected_critical_t8_o5_match_pct": dt.get(
                "projected_critical_full_match_pct_t8_o5"
            ),
        }
        for percentile in bc_percentiles:
            tag = percentile_tag(percentile)
            bc_path = (
                output_root
                / f"bc_gym_{tag}"
                / f"seed_{seed}"
                / "final_evaluation.json"
            )
            bc = json.loads(bc_path.read_text(encoding="utf-8"))
            row[f"bc_gym_{tag}_discounted_cost"] = float(bc["discounted_cost"])
            row[f"bc_gym_{tag}_episode_cost_std"] = float(
                bc["discounted_cost_std"]
            )
            row[f"bc_gym_{tag}_corrections"] = float(bc["corrections"])
            row[f"bc_gym_{tag}_raw_critical_t8_o5_match_pct"] = bc.get(
                "raw_critical_full_match_pct_t8_o5"
            )
        per_seed.append(row)

    dt_mean, dt_std = mean_and_sample_std(
        [float(row["dt_discounted_cost"]) for row in per_seed]
    )
    bc_aggregates = {}
    for percentile in bc_percentiles:
        tag = percentile_tag(percentile)
        mean, std = mean_and_sample_std(
            [float(row[f"bc_gym_{tag}_discounted_cost"]) for row in per_seed]
        )
        bc_aggregates[f"gym_{tag}"] = {
            "percentile": percentile,
            "model": "official_gym_style_mlp_bc",
            "discounted_cost_mean_across_seeds": mean,
            "discounted_cost_sample_std_across_seeds": std,
        }

    first_dt = json.loads(
        (
            output_root
            / "dt"
            / f"seed_{seeds[0]}"
            / f"selected_checkpoint_eval_{reeval_episodes}.json"
        ).read_text(encoding="utf-8")
    )
    baselines = first_dt.get("baseline_evaluations", {})
    source_costs = {
        label: float(baselines[label]["discounted_cost"])
        for label in SOURCES
        if label in baselines
    }
    best_source = min(source_costs, key=source_costs.get) if source_costs else None
    best_source_cost = source_costs.get(best_source) if best_source else None
    summary = {
        "study": f"{ENV_NAME}_threshold_only_generalization",
        "source_policies": list(SOURCES),
        "grouping_trajectory_count": 0,
        "target_grouping_reference": "t8_o5",
        "single_machine_anchor": {
            "setup_cost": SINGLE_MACHINE_SETUP_COST,
            "infinite_horizon_optimal_threshold": SINGLE_MACHINE_OPTIMAL_THRESHOLD,
        },
        "interpretation": (
            "Evidence of useful compositional generalization requires DT to improve "
            "on the best source threshold, respond correctly in t8-o5 critical "
            "contexts, and outperform the Gym-style percentile-BC controls."
        ),
        "num_seeds": len(seeds),
        "seeds": seeds,
        "reevaluation_episodes": reeval_episodes,
        "dt_discounted_cost_mean_across_seeds": dt_mean,
        "dt_discounted_cost_sample_std_across_seeds": dt_std,
        "bc_controls": bc_aggregates,
        "best_source_threshold": best_source,
        "best_source_threshold_discounted_cost": best_source_cost,
        "dt_cost_reduction_from_best_source": (
            best_source_cost - dt_mean if best_source_cost is not None else None
        ),
        "per_seed": per_seed,
        "reference_policy_evaluations": baselines,
    }
    path = output_root / "summary_threshold_only_study.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            f"Run the M{EXPECTED_NUM_MACHINES} {ENV_NAME} threshold-only DT and BC study."
        )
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
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--eval_episodes", type=int, default=25)
    parser.add_argument("--reeval_episodes", type=int, default=200)
    parser.add_argument("--reeval_seed", type=int, default=20000)
    parser.add_argument("--selection_start_step", type=int, default=6000)
    parser.add_argument("--bc_percentiles", default="10,100")
    parser.add_argument("--bc_steps", type=int, default=10000)
    parser.add_argument("--bc_warmup_steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--skip_dt", action="store_true")
    parser.add_argument("--skip_bc", action="store_true")
    parser.add_argument("--tqdm", action="store_true")
    args = parser.parse_args()

    if args.num_machines != EXPECTED_NUM_MACHINES:
        raise ValueError(
            f"This setup-cost-{EXPECTED_SETUP_COST:g} study is defined for "
            f"M{EXPECTED_NUM_MACHINES} only."
        )
    if not 0.0 < args.discount <= 1.0:
        raise ValueError("discount must be in (0, 1].")
    if args.selection_start_step > args.max_steps:
        raise ValueError("selection_start_step cannot exceed max_steps.")
    if float(get_env_spec(ENV_NAME)["cs"]) != EXPECTED_SETUP_COST:
        raise AssertionError(
            f"The experiment environment must have setup cost {EXPECTED_SETUP_COST:g}."
        )

    repo_root = Path(__file__).resolve().parent.parent
    seeds = parse_seeds(args.seeds)
    bc_percentiles = parse_percentiles(args.bc_percentiles)
    config_path, policy_paths = prepare(args, repo_root)
    if args.prepare_only:
        return

    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_root = (
        repo_root
        / "Seed runs"
        / ENV_NAME
        / f"M{args.num_machines}"
        / "threshold_only_generalization"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_dt:
        command = [
            sys.executable,
            str(repo_root / "scripts" / "run_dt_multiseed_pipeline.py"),
            "--config",
            str(config_path),
            "--output_root",
            str(output_root / "dt"),
            "--seeds",
            args.seeds,
            "--selection_start_step",
            str(args.selection_start_step),
            "--reeval_episodes",
            str(args.reeval_episodes),
            "--reeval_seed",
            str(args.reeval_seed),
        ]
        if args.tqdm:
            command.append("--tqdm")
        run(command, repo_root)

    if not args.skip_bc:
        extra_paths = [
            item.strip()
            for item in str(config.get("extra_policy_paths", "")).split(",")
            if item.strip()
        ]
        for percentile in bc_percentiles:
            tag = percentile_tag(percentile)
            for seed in seeds:
                command = [
                    sys.executable,
                    str(repo_root / "train_percentile_bc.py"),
                    "--dataset_path",
                    config["dataset_path"],
                    "--save_dir",
                    str(output_root / f"bc_gym_{tag}" / f"seed_{seed}"),
                    "--percentile",
                    str(percentile),
                    "--seed",
                    str(seed),
                    "--env_name",
                    ENV_NAME,
                    "--num_machines",
                    str(args.num_machines),
                    "--horizon",
                    str(args.horizon),
                    "--discount",
                    str(args.discount),
                    "--max_steps",
                    str(args.bc_steps),
                    "--batch_size",
                    str(config["batch_size"]),
                    "--context_len",
                    str(config["context_len"]),
                    "--hidden_dim",
                    str(config["n_embd"]),
                    "--n_layer",
                    str(config["n_block"]),
                    "--dropout",
                    str(config["dropout"]),
                    "--learning_rate",
                    str(config["learning_rate"]),
                    "--weight_decay",
                    "0.01",
                    "--lr_schedule",
                    str(config["lr_schedule"]),
                    "--warmup_steps",
                    str(args.bc_warmup_steps),
                    "--grad_clip_norm",
                    str(config["grad_clip_norm"]),
                    "--eval_episodes",
                    str(args.reeval_episodes),
                    "--eval_seed",
                    str(args.reeval_seed),
                    "--policy_path",
                    str(policy_paths["t8_o5"]),
                    "--extra_policy_paths",
                    *extra_paths,
                    "--device",
                    args.device,
                ]
                if args.tqdm:
                    command.append("--tqdm")
                run(command, repo_root)

    summary_path = summarize(
        output_root,
        seeds,
        args.reeval_episodes,
        bc_percentiles,
    )
    print(f"[DONE] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
