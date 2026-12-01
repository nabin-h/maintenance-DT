from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


SEEDS = (123, 234, 345)
MAX_PARALLEL_SEEDS = 1
MAX_STEPS = 20_000
EVAL_INTERVAL = 500
CHECKPOINT_INTERVAL = 500
CHECKPOINT_EVAL_EPISODES = 25
REEVAL_EPISODES = 200
REEVAL_SEED = 20_000
SELECTION_START_STEP = 10_000
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
WARMUP_STEPS = 2_000
LR_SCHEDULE = "warmup_constant"


def run(command: list[str], repo_root: Path) -> None:
    print("[CMD]", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=repo_root, check=True)


def apply_protocol(base_config: dict) -> dict:
    config = dict(base_config)
    config.update(
        {
            "max_steps": MAX_STEPS,
            "eval_interval": EVAL_INTERVAL,
            "eval_steps": ",".join(
                str(step) for step in range(EVAL_INTERVAL, MAX_STEPS + 1, EVAL_INTERVAL)
            ),
            "checkpoint_interval": CHECKPOINT_INTERVAL,
            "eval_episodes": CHECKPOINT_EVAL_EPISODES,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "lr_schedule": LR_SCHEDULE,
            "warmup_steps": WARMUP_STEPS,
            "device": "cuda",
        }
    )
    return config


def prepare_config(repo_root: Path, python: str) -> Path:
    wrapper = repo_root / "scripts" / "run_dt_gamma_v3_homogeneous_grouping.py"
    prepare_command = [
        python,
        str(wrapper),
        "--num_machines",
        "40",
        "--setup_cost_per_machine",
        "25",
        "--num_episodes",
        "20000",
        "--horizon",
        "100",
        "--discount",
        "0.95",
        "--dataset_seed",
        "42",
        "--seeds",
        ",".join(str(seed) for seed in SEEDS),
        "--max_steps",
        str(MAX_STEPS),
        "--learning_rate",
        str(LEARNING_RATE),
        "--warmup_steps",
        str(WARMUP_STEPS),
        "--eval_interval",
        str(EVAL_INTERVAL),
        "--eval_episodes",
        str(CHECKPOINT_EVAL_EPISODES),
        "--reeval_episodes",
        str(REEVAL_EPISODES),
        "--reeval_seed",
        str(REEVAL_SEED),
        "--selection_start_step",
        str(SELECTION_START_STEP),
        "--device",
        "cuda",
        "--prepare_only",
    ]
    run(prepare_command, repo_root)

    base_path = repo_root / "configs" / "generated" / "M40_gamma_v3_cs1000_dt.json"
    if not base_path.is_file():
        raise FileNotFoundError(f"Expected generated base configuration: {base_path}")
    with base_path.open("r", encoding="utf-8") as handle:
        config = apply_protocol(json.load(handle))

    config_path = (
        repo_root
        / "configs"
        / "generated"
        / "M40_gamma_v3_cs1000_dt_20k_original_schedule.json"
    )
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"[CONFIG] {config_path}", flush=True)
    return config_path


def write_protocol_manifest(output_root: Path, config_path: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "DT homogeneous gamma-v3 M40 Cs1000",
        "seeds": list(SEEDS),
        "parallel_seeds": MAX_PARALLEL_SEEDS,
        "max_steps": MAX_STEPS,
        "checkpoint_interval": CHECKPOINT_INTERVAL,
        "checkpoint_evaluation_interval": EVAL_INTERVAL,
        "checkpoint_evaluation_steps": list(
            range(EVAL_INTERVAL, MAX_STEPS + 1, EVAL_INTERVAL)
        ),
        "checkpoint_evaluation_episodes": CHECKPOINT_EVAL_EPISODES,
        "selection_start_step": SELECTION_START_STEP,
        "selected_checkpoint_reevaluation_episodes": REEVAL_EPISODES,
        "selected_checkpoint_reevaluation_seed": REEVAL_SEED,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "lr_schedule": LR_SCHEDULE,
        "warmup_steps": WARMUP_STEPS,
        "training_dropout": 0.1,
        "rollout_evaluation_mode": "eval_dropout_disabled",
        "config_path": str(config_path),
        "progress_metric": "discounted_return",
    }
    (output_root / "experiment_protocol.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train seeds 123, 234, and 345 sequentially for the homogeneous "
            "gamma-v3 M40/Cs1000 DT setup using the original-style learning-rate "
            "schedule, then select, reevaluate, summarize, and plot the runs."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the frozen protocol and commands without preparing or training.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse existing seed outputs and redo selection, reevaluation, and plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    python = sys.executable
    output_root = (
        repo_root
        / "Seed runs"
        / "new_runs"
        / "gamma_v3_cs1000"
        / "M40"
        / "plausible_mix_dt"
    )
    config_path = (
        repo_root
        / "configs"
        / "generated"
        / "M40_gamma_v3_cs1000_dt_20k_original_schedule.json"
    )

    pipeline_command = [
        python,
        str(repo_root / "scripts" / "run_dt_multiseed_pipeline.py"),
        "--config",
        str(config_path),
        "--output_root",
        str(output_root),
        "--seeds",
        ",".join(str(seed) for seed in SEEDS),
        "--selection_start_step",
        str(SELECTION_START_STEP),
        "--val_loss_tolerance_frac",
        "0.05",
        "--patience_evals",
        "4",
        "--reeval_episodes",
        str(REEVAL_EPISODES),
        "--reeval_seed",
        str(REEVAL_SEED),
        "--max_parallel_seeds",
        str(MAX_PARALLEL_SEEDS),
    ]
    if args.skip_train:
        pipeline_command.append("--skip_train")

    plot_command = [
        python,
        str(repo_root / "scripts" / "plot_dt_multiseed_cost_curves.py"),
        "--output_root",
        str(output_root),
    ]

    print(f"[REPO] {repo_root}", flush=True)
    print(f"[OUTPUT] {output_root}", flush=True)
    print(
        "[PLAN] 3 sequential seeds; 20,000 updates each; checkpoints and "
        "25-episode dropout-off evaluations every 500 updates; selected "
        "checkpoint reevaluated on 200 episodes.",
        flush=True,
    )
    if args.dry_run:
        print("[CONFIG] generated at runtime from the frozen protocol", flush=True)
        print("[CMD]", subprocess.list2cmdline(pipeline_command), flush=True)
        print("[CMD]", subprocess.list2cmdline(plot_command), flush=True)
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this three-seed experiment")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)

    config_path = prepare_config(repo_root, python)
    write_protocol_manifest(output_root, config_path)
    run(pipeline_command, repo_root)
    run(plot_command, repo_root)

    print(f"[DONE] Summary: {output_root / 'summary_multiseed.json'}", flush=True)
    print(
        "[DONE] Discounted-return plot: "
        f"{output_root / 'plots' / 'dt_multiseed_discounted_return_progress.png'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
