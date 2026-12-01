from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


SEEDS = (123, 234, 345)
RESUME_STEP = 20_000
MAX_STEPS = 30_000
MAX_PARALLEL_SEEDS = 1
EVAL_INTERVAL = 500
CHECKPOINT_INTERVAL = 500
CHECKPOINT_EVAL_EPISODES = 25
REEVAL_EPISODES = 200
FRESH_REEVAL_SEED = 50_000
SELECTION_START_STEP = 20_000
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
WARMUP_STEPS = 2_000
LR_SCHEDULE = "warmup_constant"


def run(command: list[str], repo_root: Path) -> None:
    print("[CMD]", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=repo_root, check=True)


def apply_continuation_protocol(base_config: dict) -> dict:
    config = dict(base_config)
    config.update(
        {
            "max_steps": MAX_STEPS,
            "eval_interval": EVAL_INTERVAL,
            "eval_steps": ",".join(
                str(step)
                for step in range(EVAL_INTERVAL, MAX_STEPS + 1, EVAL_INTERVAL)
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
    for key in ("resume_checkpoint_dir", "resume_step", "restart_lr_on_resume"):
        config.pop(key, None)
    return config


def prepare_config(repo_root: Path) -> Path:
    source_path = (
        repo_root
        / "configs"
        / "generated"
        / "M40_gamma_v3_cs1000_dt_20k_original_schedule.json"
    )
    if not source_path.is_file():
        raise FileNotFoundError(
            "The original 20k generated config is missing: "
            f"{source_path}. Run the 20k runner once with --dry-run disabled on "
            "the machine that owns the checkpoints."
        )
    with source_path.open("r", encoding="utf-8") as handle:
        config = apply_continuation_protocol(json.load(handle))

    config_path = (
        repo_root
        / "configs"
        / "generated"
        / "M40_gamma_v3_cs1000_dt_30k_continuation.json"
    )
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"[CONFIG] {config_path}", flush=True)
    return config_path


def verify_resume_inputs(output_root: Path, required_step: int) -> None:
    missing: list[Path] = []
    for seed in SEEDS:
        run_dir = output_root / f"seed_{seed}"
        checkpoint = run_dir / "checkpoints" / f"step_{required_step:07d}"
        for name in ("model.pt", "optimizer.pt", "training_state.pt"):
            path = checkpoint / name
            if not path.is_file():
                missing.append(path)
        for name in (f"{seed}_eval.json", f"{seed}_loss.json", "timing.json"):
            path = run_dir / name
            if not path.is_file():
                missing.append(path)
    if missing:
        formatted = "\n  ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Cannot continue until these step-{required_step} run files exist:\n  "
            f"{formatted}"
        )


def archive_pre_continuation_results(
    output_root: Path,
    resume_step: int = RESUME_STEP,
) -> Path:
    archive_root = (
        output_root / "continuation_archive" / f"before_step_{resume_step:07d}"
    )
    for source in sorted(output_root.glob("*.json")):
        destination = archive_root / source.name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            print(f"[ARCHIVE] {destination}", flush=True)

    for seed in SEEDS:
        run_dir = output_root / f"seed_{seed}"
        seed_archive = archive_root / f"seed_{seed}"
        for source in sorted(run_dir.glob("*.json")):
            destination = seed_archive / source.name
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                print(f"[ARCHIVE] {destination}", flush=True)
    return archive_root


def write_protocol_manifest(
    output_root: Path,
    config_path: Path,
    archive_root: Path,
) -> None:
    manifest = {
        "experiment": "DT homogeneous gamma-v3 M40 Cs1000, 20k-to-30k continuation",
        "seeds": list(SEEDS),
        "parallel_seeds": MAX_PARALLEL_SEEDS,
        "resume_step": RESUME_STEP,
        "max_steps": MAX_STEPS,
        "continuation_updates_per_seed": MAX_STEPS - RESUME_STEP,
        "checkpoint_interval": CHECKPOINT_INTERVAL,
        "checkpoint_evaluation_interval": EVAL_INTERVAL,
        "checkpoint_evaluation_steps": list(
            range(RESUME_STEP + EVAL_INTERVAL, MAX_STEPS + 1, EVAL_INTERVAL)
        ),
        "checkpoint_evaluation_episodes": CHECKPOINT_EVAL_EPISODES,
        "selection_start_step": SELECTION_START_STEP,
        "selected_checkpoint_reevaluation_episodes": REEVAL_EPISODES,
        "selected_checkpoint_reevaluation_seed": FRESH_REEVAL_SEED,
        "fresh_final_evaluation_seed_block": [
            FRESH_REEVAL_SEED,
            FRESH_REEVAL_SEED + REEVAL_EPISODES - 1,
        ],
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "lr_schedule": LR_SCHEDULE,
        "warmup_steps": WARMUP_STEPS,
        "scheduler_resume": "aligned_to_global_step_without_restarting_warmup",
        "training_dropout": 0.1,
        "rollout_evaluation_mode": "eval_dropout_disabled",
        "continuation_rng_note": (
            "The legacy 20k checkpoint stores model, optimizer, and step but not "
            "the minibatch RNG state. Continuation therefore restores the learned "
            "parameters and AdamW moments exactly, then begins a deterministic new "
            "minibatch sampling stream from the same training seed."
        ),
        "pre_continuation_archive": str(archive_root),
        "config_path": str(config_path),
        "progress_metric": "discounted_return",
    }
    (output_root / "experiment_protocol.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def write_combined_timing(output_root: Path, archive_root: Path) -> None:
    rows = []
    for seed in SEEDS:
        original_path = archive_root / f"seed_{seed}" / "timing.json"
        continuation_path = output_root / f"seed_{seed}" / "timing.json"
        if not original_path.is_file() or not continuation_path.is_file():
            continue
        original = json.loads(original_path.read_text(encoding="utf-8"))
        continuation = json.loads(continuation_path.read_text(encoding="utf-8"))
        combined = {
            "seed": seed,
            "start_step": 0,
            "completed_train_steps": MAX_STEPS,
            "phases": [
                {"name": "initial_0_to_20000", **original},
                {"name": "continuation_20000_to_30000", **continuation},
            ],
            "combined_train_wall_time_sec": float(
                original.get("train_wall_time_sec", 0.0)
            )
            + float(continuation.get("train_wall_time_sec", 0.0)),
            "combined_checkpoint_eval_wall_time_sec": float(
                original.get("eval_wall_time_sec", 0.0)
            )
            + float(continuation.get("eval_wall_time_sec", 0.0)),
            "combined_phase_wall_time_sec": float(
                original.get("total_wall_time_sec", 0.0)
            )
            + float(continuation.get("total_wall_time_sec", 0.0)),
            "note": (
                "Combined phase time excludes the separate selected-checkpoint "
                "200-episode reevaluations run by the pipeline."
            ),
        }
        destination = output_root / f"seed_{seed}" / "timing_0_to_30000.json"
        destination.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        rows.append(combined)

    summary = {
        "seeds": list(SEEDS),
        "num_seeds_with_combined_timing": len(rows),
        "sequential_combined_phase_wall_time_sec": sum(
            row["combined_phase_wall_time_sec"] for row in rows
        ),
        "per_seed": [
            {
                key: row[key]
                for key in (
                    "seed",
                    "combined_train_wall_time_sec",
                    "combined_checkpoint_eval_wall_time_sec",
                    "combined_phase_wall_time_sec",
                )
            }
            for row in rows
        ],
    }
    (output_root / "timing_0_to_30000_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Continue the three homogeneous gamma-v3 M40/Cs1000 DT seeds "
            "sequentially from 20k to 30k, then reselect and evaluate on a fresh "
            "200-episode seed block."
        )
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help=(
            "Existing 20k result directory. Defaults to Seed "
            "runs/new_runs/gamma_v3_cs1000/M40/plausible_mix_dt."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the frozen protocol and commands without changing files.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse completed 30k histories and redo selection, reevaluation, and plots.",
    )
    parser.add_argument("--tqdm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    python = sys.executable
    output_root = args.output_root or (
        repo_root
        / "Seed runs"
        / "new_runs"
        / "gamma_v3_cs1000"
        / "M40"
        / "plausible_mix_dt"
    )
    output_root = output_root.resolve()
    config_path = (
        repo_root
        / "configs"
        / "generated"
        / "M40_gamma_v3_cs1000_dt_30k_continuation.json"
    )
    archive_root = (
        output_root / "continuation_archive" / f"before_step_{RESUME_STEP:07d}"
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
        str(FRESH_REEVAL_SEED),
        "--max_parallel_seeds",
        str(MAX_PARALLEL_SEEDS),
    ]
    if args.skip_train:
        pipeline_command.append("--skip_train")
    else:
        pipeline_command.extend(["--resume_step", str(RESUME_STEP)])
    if args.tqdm:
        pipeline_command.append("--tqdm")

    plot_command = [
        python,
        str(repo_root / "scripts" / "plot_dt_multiseed_cost_curves.py"),
        "--output_root",
        str(output_root),
    ]

    print(f"[REPO] {repo_root}", flush=True)
    print(f"[OUTPUT] {output_root}", flush=True)
    print(
        "[PLAN] Resume seeds 123, 234, and 345 sequentially at step 20,000; "
        "continue to 30,000; save and run 25-episode dropout-off evaluations "
        "every 500 updates; select from steps 20,000-30,000; reevaluate the "
        "selected checkpoint on fresh environment seeds 50,000-50,199.",
        flush=True,
    )
    if args.dry_run:
        print("[CONFIG] generated from the existing frozen 20k config", flush=True)
        print("[CMD]", subprocess.list2cmdline(pipeline_command), flush=True)
        print("[CMD]", subprocess.list2cmdline(plot_command), flush=True)
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this three-seed continuation")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)

    verify_resume_inputs(output_root, MAX_STEPS if args.skip_train else RESUME_STEP)
    if not args.skip_train:
        archive_root = archive_pre_continuation_results(output_root)
    elif not archive_root.is_dir():
        raise FileNotFoundError(
            f"Pre-continuation archive is missing: {archive_root}"
        )

    config_path = prepare_config(repo_root)
    write_protocol_manifest(output_root, config_path, archive_root)
    run(pipeline_command, repo_root)
    run(plot_command, repo_root)
    write_combined_timing(output_root, archive_root)

    print(f"[DONE] Summary: {output_root / 'summary_multiseed.json'}", flush=True)
    print(
        "[DONE] Discounted-return plot: "
        f"{output_root / 'plots' / 'dt_multiseed_discounted_return_progress.png'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
