"""Run the frozen TD3+BC gamma-v3 benchmark across all paper settings.

The algorithm settings in this runner are intentionally not command-line
options.  They are the frozen settings selected on the development study and
must remain identical across the benchmark matrix.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.gamma_v3_experiment import (  # noqa: E402
    ENVIRONMENTS,
    dataset_files,
    environment_name,
    parse_csv,
    prepare_study,
    write_json,
)


FROZEN_CONFIG = {
    "alpha": 0.5,
    "max_steps": 100_000,
    "batch_size": 256,
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "discount": 0.95,
    "tau": 0.005,
    "policy_noise": 0.2,
    "noise_clip": 0.5,
    "policy_freq": 2,
    "hidden_dims": "256,256",
    "action_representation": "signed",
    "normalize_states": True,
    "state_norm_eps": 1e-3,
    "action_threshold": 0.5,
    "checkpoint_selection": "final_100000_step_checkpoint",
}

DEFAULT_SUITE_NAME = "gamma_v3_td3bc_frozen_alpha0p5_100k"
CHECKPOINT_PATTERN = re.compile(r"step_(\d+)$")


@dataclass(frozen=True)
class StudySpec:
    machine_type: str
    setup_cost_per_machine: int
    num_machines: int
    mode: str
    env_name: str


def run(command: list[str], repo_root: Path) -> None:
    print("[CMD]", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=repo_root, check=True)


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.mean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
    }


def requested_studies(
    machine_types: list[str],
    setup_costs: list[int],
    machine_counts: list[int],
    modes: list[str],
) -> list[StudySpec]:
    invalid_types = sorted(set(machine_types) - {"homogeneous", "heterogeneous"})
    invalid_modes = sorted(set(modes) - {"plausible", "threshold"})
    if invalid_types:
        raise ValueError(f"Unsupported machine types: {invalid_types}")
    if invalid_modes:
        raise ValueError(f"Unsupported dataset modes: {invalid_modes}")

    studies = []
    for machine_type in machine_types:
        for setup_cost in setup_costs:
            for num_machines in machine_counts:
                key = (machine_type, setup_cost, num_machines)
                if key not in ENVIRONMENTS:
                    raise ValueError(f"Unsupported gamma-v3 study: {key}")
                env_name = environment_name(*key)
                for mode in modes:
                    studies.append(StudySpec(
                        machine_type=machine_type,
                        setup_cost_per_machine=setup_cost,
                        num_machines=num_machines,
                        mode=mode,
                        env_name=env_name,
                    ))
    return studies


def completed_diagnostic(path: Path) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    return rows[0] if rows else None


def checkpoint_complete(path: Path) -> bool:
    required = (
        "actor.pt",
        "actor_target.pt",
        "critic1.pt",
        "critic2.pt",
        "critic1_target.pt",
        "critic2_target.pt",
        "actor_optim.pt",
        "critic_optim.pt",
        "training_state.pt",
        "td3bc_metadata.json",
        "state_normalization.npz",
    )
    return path.is_dir() and all((path / name).is_file() for name in required)


def latest_checkpoint(run_dir: Path, before_step: int) -> tuple[int, Path] | None:
    candidates = []
    checkpoint_root = run_dir / "checkpoints"
    if not checkpoint_root.is_dir():
        return None
    for path in checkpoint_root.iterdir():
        match = CHECKPOINT_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if step < before_step and checkpoint_complete(path):
            candidates.append((step, path))
    return max(candidates, default=None, key=lambda item: item[0])


def result_row(diagnostic: dict, seed: int, checkpoint_dir: Path) -> dict:
    action_representation = diagnostic.get("action_representation")
    normalization_loaded = bool(diagnostic.get("state_normalization_loaded", False))
    if action_representation != FROZEN_CONFIG["action_representation"]:
        raise RuntimeError(
            f"Checkpoint action representation is {action_representation!r}, expected 'signed'"
        )
    if not normalization_loaded:
        raise RuntimeError("Checkpoint did not load the required state normalization")
    return {
        "seed": int(seed),
        "selected_step": int(FROZEN_CONFIG["max_steps"]),
        "checkpoint_dir": str(checkpoint_dir),
        "discounted_cost": float(diagnostic["discounted_cost"]),
        "discounted_cost_std": float(diagnostic["discounted_cost_std"]),
        "undiscounted_cost": float(diagnostic["cost"]),
        "undiscounted_cost_std": float(diagnostic["cost_std"]),
        "raw_action_activation_rate": float(diagnostic["raw_action_activation_rate"]),
        "raw_all_zero_action_pct": float(diagnostic["raw_all_zero_action_pct"]),
        "executed_action_activation_rate": float(diagnostic["action_activation_rate"]),
        "corrections": float(diagnostic["corrections"]),
        "raw_invalid_action_rate": float(diagnostic["raw_invalid_action_rate"]),
        "continuous_action_mean": float(diagnostic["continuous_action_mean"]),
        "continuous_action_p50": float(diagnostic["continuous_action_p50"]),
        "continuous_action_p95": float(diagnostic["continuous_action_p95"]),
        "continuous_action_max": float(diagnostic["continuous_action_max"]),
        "action_representation": action_representation,
        "state_normalization_loaded": normalization_loaded,
    }


def study_summary(spec: dict, seed_rows: list[dict]) -> dict:
    return {
        **spec,
        "per_seed": seed_rows,
        "discounted_cost_across_seeds": summarize(
            [row["discounted_cost"] for row in seed_rows]
        ),
        "undiscounted_cost_across_seeds": summarize(
            [row["undiscounted_cost"] for row in seed_rows]
        ),
        "raw_action_activation_rate_across_seeds": summarize(
            [row["raw_action_activation_rate"] for row in seed_rows]
        ),
        "raw_all_zero_action_pct_across_seeds": summarize(
            [row["raw_all_zero_action_pct"] for row in seed_rows]
        ),
        "corrections_across_seeds": summarize(
            [row["corrections"] for row in seed_rows]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the frozen alpha=0.5 signed-action TD3+BC benchmark on the exact "
            "gamma-v3 datasets used by DT. Defaults cover 8 environments x 2 modes."
        )
    )
    parser.add_argument("--dt_repo", default="../dt_machine")
    parser.add_argument("--machine_types", default="homogeneous,heterogeneous")
    parser.add_argument("--setup_cost_per_machine", default="5,25")
    parser.add_argument("--num_machines", default="20,40")
    parser.add_argument("--modes", default="plausible,threshold")
    parser.add_argument("--num_episodes", type=int, default=20_000)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--dataset_seed", type=int, default=42)
    parser.add_argument("--seeds", default="123")
    parser.add_argument("--eval_interval", type=int, default=5_000)
    parser.add_argument("--eval_episodes", type=int, default=25)
    parser.add_argument("--reeval_episodes", type=int, default=200)
    parser.add_argument("--reeval_seed", type=int, default=20_000)
    parser.add_argument("--suite_name", default=DEFAULT_SUITE_NAME)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_missing_datasets", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--list_studies", action="store_true")
    parser.add_argument("--tqdm", action="store_true")
    args = parser.parse_args()

    if re.fullmatch(r"[A-Za-z0-9_-]+", args.suite_name) is None:
        raise ValueError("suite_name may contain only letters, numbers, '_' and '-'")
    if FROZEN_CONFIG["max_steps"] % args.eval_interval:
        raise ValueError("eval_interval must divide 100000 so the final checkpoint is saved")

    repo_root = REPO_ROOT
    dt_repo = (repo_root / args.dt_repo).resolve()
    machine_types = parse_csv(args.machine_types)
    setup_costs = parse_csv(args.setup_cost_per_machine, int)
    machine_counts = parse_csv(args.num_machines, int)
    modes = parse_csv(args.modes)
    seeds = parse_csv(args.seeds, int)
    hidden_dims = parse_csv(FROZEN_CONFIG["hidden_dims"], int)
    studies = requested_studies(machine_types, setup_costs, machine_counts, modes)

    if args.list_studies:
        print(json.dumps([asdict(item) for item in studies], indent=2))
        return

    suite_root = repo_root / "Seed runs" / args.suite_name
    plan_path = suite_root / "experiment_plan.json"
    missing_path = suite_root / "missing_datasets.json"

    missing = []
    available = []
    for item in studies:
        dataset_path, metadata_path = dataset_files(
            dt_repo,
            item.env_name,
            item.num_machines,
            item.mode,
            args.num_episodes,
        )
        absent = [str(path.resolve()) for path in (dataset_path, metadata_path) if not path.is_file()]
        if absent:
            missing.append({**asdict(item), "missing_paths": absent})
        else:
            available.append(item)

    plan = {
        "method": "TD3+BC",
        "purpose": "frozen gamma-v3 paper benchmark",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dt_repo": str(dt_repo),
        "frozen_config": FROZEN_CONFIG,
        "training_seeds": seeds,
        "eval_interval": args.eval_interval,
        "eval_episodes": args.eval_episodes,
        "reeval_episodes": args.reeval_episodes,
        "reeval_seed": args.reeval_seed,
        "requested_studies": [asdict(item) for item in studies],
        "available_study_count": len(available),
        "missing_study_count": len(missing),
    }
    write_json(plan_path, plan)
    write_json(missing_path, {"missing_studies": missing})
    if missing and not args.skip_missing_datasets:
        details = "\n".join(
            f"  - {item['env_name']} M{item['num_machines']} {item['mode']}: "
            + ", ".join(item["missing_paths"])
            for item in missing
        )
        raise FileNotFoundError(
            "Missing datasets were found during preflight; no training was started.\n"
            + details
        )

    suite_rows = []
    for study_index, item in enumerate(available, start=1):
        print(
            f"[STUDY {study_index}/{len(available)}] {item.env_name} "
            f"M{item.num_machines} {item.mode}",
            flush=True,
        )
        study = prepare_study(
            repo_root,
            dt_repo,
            item.machine_type,
            item.setup_cost_per_machine,
            item.num_machines,
            item.mode,
            args.num_episodes,
            args.horizon,
            FROZEN_CONFIG["discount"],
            args.dataset_seed,
        )
        output_root = suite_root / item.env_name / f"M{item.num_machines}" / item.mode
        spec = {
            "method": "TD3+BC adapted to binary actions",
            **asdict(item),
            "dataset_path": str(study.dataset_path),
            "metadata_path": str(study.metadata_path),
            "training_seeds": seeds,
            "frozen_config": FROZEN_CONFIG,
            "reevaluation_episodes": args.reeval_episodes,
            "reevaluation_seed": args.reeval_seed,
        }
        write_json(output_root / "experiment_spec.json", spec)
        if args.prepare_only:
            print(f"[PREPARED] {output_root}", flush=True)
            continue

        seed_rows = []
        for seed in seeds:
            run_dir = output_root / f"seed_{seed}"
            final_checkpoint = (
                run_dir / "checkpoints" / f"step_{FROZEN_CONFIG['max_steps']:07d}"
            )
            diagnostic_json = (
                run_dir
                / f"final_reeval_{args.reeval_episodes}_threshold_0p5.json"
            )
            diagnostic = completed_diagnostic(diagnostic_json) if args.resume else None

            if diagnostic is None:
                if not args.skip_train and not checkpoint_complete(final_checkpoint):
                    train_command = [
                        sys.executable,
                        str(repo_root / "train_gamma_v3_td3bc.py"),
                        "--dataset_path", str(study.dataset_path),
                        "--save_dir", str(run_dir),
                        "--seed", str(seed),
                        "--env_name", study.env_name,
                        "--num_machines", str(item.num_machines),
                        "--horizon", str(args.horizon),
                        "--max_steps", str(FROZEN_CONFIG["max_steps"]),
                        "--eval_interval", str(args.eval_interval),
                        "--checkpoint_interval", str(args.eval_interval),
                        "--log_interval", "500",
                        "--eval_episodes", str(args.eval_episodes),
                        "--batch_size", str(FROZEN_CONFIG["batch_size"]),
                        "--discount", str(FROZEN_CONFIG["discount"]),
                        "--actor_lr", str(FROZEN_CONFIG["actor_lr"]),
                        "--critic_lr", str(FROZEN_CONFIG["critic_lr"]),
                        "--tau", str(FROZEN_CONFIG["tau"]),
                        "--policy_noise", str(FROZEN_CONFIG["policy_noise"]),
                        "--noise_clip", str(FROZEN_CONFIG["noise_clip"]),
                        "--policy_freq", str(FROZEN_CONFIG["policy_freq"]),
                        "--alpha", str(FROZEN_CONFIG["alpha"]),
                        "--hidden_dims", FROZEN_CONFIG["hidden_dims"],
                        "--action_representation", FROZEN_CONFIG["action_representation"],
                        "--normalize_states",
                        "--state_norm_eps", str(FROZEN_CONFIG["state_norm_eps"]),
                        "--policy_path", str(study.policy_path),
                        "--extra_policy_paths", ",".join(
                            str(path) for path in study.extra_policy_paths
                        ),
                        "--device", args.device,
                    ]
                    if args.resume:
                        resume_from = latest_checkpoint(
                            run_dir, int(FROZEN_CONFIG["max_steps"])
                        )
                        if resume_from is not None:
                            resume_step, resume_path = resume_from
                            train_command.extend([
                                "--resume_checkpoint_dir", str(resume_path),
                                "--resume_step", str(resume_step),
                            ])
                            print(
                                f"[RESUME TRAINING] seed={seed} step={resume_step}",
                                flush=True,
                            )
                    if args.tqdm:
                        train_command.append("--tqdm")
                    run(train_command, repo_root)

                if not checkpoint_complete(final_checkpoint):
                    raise FileNotFoundError(
                        f"Required final checkpoint is missing or incomplete: {final_checkpoint}"
                    )

                diagnostic_command = [
                    sys.executable,
                    str(repo_root / "scripts" / "reevaluate_td3bc_action_thresholds.py"),
                    "--repo_root", str(repo_root),
                    "--checkpoint_dirs", str(final_checkpoint),
                    "--thresholds", str(FROZEN_CONFIG["action_threshold"]),
                    "--env_name", study.env_name,
                    "--num_machines", str(item.num_machines),
                    "--horizon", str(args.horizon),
                    "--episodes", str(args.reeval_episodes),
                    "--discount", str(FROZEN_CONFIG["discount"]),
                    "--seed", str(args.reeval_seed),
                    "--policy_path", str(study.policy_path),
                ]
                if study.extra_policy_paths:
                    diagnostic_command.extend([
                        "--extra_policy_paths",
                        *[str(path) for path in study.extra_policy_paths],
                    ])
                diagnostic_command.extend([
                    "--hidden_dims", *[str(value) for value in hidden_dims],
                    "--actor_lr", str(FROZEN_CONFIG["actor_lr"]),
                    "--critic_lr", str(FROZEN_CONFIG["critic_lr"]),
                    "--tau", str(FROZEN_CONFIG["tau"]),
                    "--policy_noise", str(FROZEN_CONFIG["policy_noise"]),
                    "--noise_clip", str(FROZEN_CONFIG["noise_clip"]),
                    "--policy_freq", str(FROZEN_CONFIG["policy_freq"]),
                    "--alpha", str(FROZEN_CONFIG["alpha"]),
                    "--device", args.device,
                    "--output_json", str(diagnostic_json),
                ])
                run(diagnostic_command, repo_root)
                diagnostic = completed_diagnostic(diagnostic_json)
            else:
                print(
                    f"[RESUME COMPLETE] {item.env_name} {item.mode} seed={seed}",
                    flush=True,
                )

            if diagnostic is None:
                raise RuntimeError(f"Missing diagnostic result: {diagnostic_json}")
            seed_rows.append(result_row(diagnostic, seed, final_checkpoint))
            write_json(output_root / "summary.json", study_summary(spec, seed_rows))

        summary = study_summary(spec, seed_rows)
        write_json(output_root / "summary.json", summary)
        suite_rows.append(summary)
        write_json(
            suite_root / "suite_summary.json",
            {
                "method": "TD3+BC adapted to binary actions",
                "frozen_config": FROZEN_CONFIG,
                "completed_study_count": len(suite_rows),
                "requested_study_count": len(studies),
                "studies": suite_rows,
            },
        )

    print(f"[WROTE] {suite_root / 'suite_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
