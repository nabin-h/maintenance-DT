from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_dt_m40_cs1000_continue_30k_to_40k import (
    CHECKPOINT_EVAL_EPISODES,
    CHECKPOINT_INTERVAL,
    EVAL_INTERVAL,
    FRESH_REEVAL_SEED,
    LEARNING_RATE,
    LR_SCHEDULE,
    MAX_STEPS,
    REEVAL_EPISODES,
    RESUME_STEP,
    SELECTION_START_STEP,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    prepare_config,
)
from scripts.run_dt_multiseed_pipeline import build_train_command


ALL_SEEDS = (123, 234, 345)
TRAIN_SEEDS = (234, 345)
MAX_PARALLEL_SEEDS = 1


def run(command: list[str], repo_root: Path) -> None:
    print("[CMD]", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=repo_root, check=True)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def verify_inputs(output_root: Path, skip_train: bool) -> None:
    missing: list[Path] = []
    for seed in ALL_SEEDS:
        run_dir = output_root / f"seed_{seed}"
        required_step = MAX_STEPS if seed == 123 or skip_train else RESUME_STEP
        checkpoint = run_dir / "checkpoints" / f"step_{required_step:07d}"
        for name in ("model.pt", "optimizer.pt", "training_state.pt"):
            if not (checkpoint / name).is_file():
                missing.append(checkpoint / name)
        for name in (f"{seed}_eval.json", f"{seed}_loss.json"):
            if not (run_dir / name).is_file():
                missing.append(run_dir / name)
        if not (run_dir / "timing_0_to_30000.json").is_file():
            missing.append(run_dir / "timing_0_to_30000.json")
    if missing:
        raise FileNotFoundError(
            "Cannot finalize the 40k study because these files are missing:\n  "
            + "\n  ".join(str(path) for path in missing)
        )

    seed123_dir = output_root / "seed_123"
    for name in ("123_eval.json", "123_loss.json"):
        rows = load_json(seed123_dir / name)
        if not any(int(row["step"]) == MAX_STEPS for row in rows):
            raise ValueError(f"Seed 123 history does not contain step {MAX_STEPS}: {name}")

    if not skip_train:
        for seed in TRAIN_SEEDS:
            timing = load_json(output_root / f"seed_{seed}" / "timing_0_to_30000.json")
            if int(timing.get("completed_train_steps", -1)) != RESUME_STEP:
                raise ValueError(
                    f"Seed {seed} timing history does not end at step {RESUME_STEP}."
                )


def archive_pre_finalization(output_root: Path) -> Path:
    archive_root = output_root / "finalization_archive" / "before_final_40k"
    for source in sorted(output_root.glob("*.json")):
        destination = archive_root / source.name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            print(f"[ARCHIVE] {destination}", flush=True)
    for seed in ALL_SEEDS:
        run_dir = output_root / f"seed_{seed}"
        seed_archive = archive_root / f"seed_{seed}"
        for source in sorted(run_dir.glob("*.json")):
            destination = seed_archive / source.name
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                print(f"[ARCHIVE] {destination}", flush=True)
    return archive_root


def build_training_commands(
    repo_root: Path,
    config_path: Path,
    output_root: Path,
    show_progress: bool,
) -> list[list[str]]:
    commands = []
    for seed in TRAIN_SEEDS:
        commands.append(
            build_train_command(
                repo_root=repo_root,
                config_path=config_path,
                save_dir=output_root / f"seed_{seed}",
                seed=seed,
                show_progress=show_progress,
                resume_step=RESUME_STEP,
            )
        )
    return commands


def build_final_pipeline_command(
    repo_root: Path,
    config_path: Path,
    output_root: Path,
    show_progress: bool,
) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "scripts" / "run_dt_multiseed_pipeline.py"),
        "--config",
        str(config_path),
        "--output_root",
        str(output_root),
        "--seeds",
        ",".join(str(seed) for seed in ALL_SEEDS),
        "--selection_start_step",
        str(SELECTION_START_STEP),
        "--selection_end_step",
        str(MAX_STEPS),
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
        "--skip_train",
    ]
    if show_progress:
        command.append("--tqdm")
    return command


def build_plot_command(repo_root: Path, output_root: Path) -> list[str]:
    return [
        sys.executable,
        str(repo_root / "scripts" / "plot_dt_multiseed_cost_curves.py"),
        "--output_root",
        str(output_root),
    ]


def write_protocol(
    output_root: Path,
    config_path: Path,
    archive_root: Path,
) -> None:
    write_json(
        output_root / "experiment_protocol.json",
        {
            "experiment": "DT homogeneous gamma-v3 M40 Cs1000 final 40k study",
            "seeds": list(ALL_SEEDS),
            "budget_selection_seed": 123,
            "budget_selection_evidence": (
                "A preregistered seed-123 constant-LR 30k-to-50k probe found only "
                "0.77% late-window cost improvement, below the 1% threshold. A "
                "paired resume-cosine probe did not improve cost."
            ),
            "final_training_budget": MAX_STEPS,
            "physically_trained_in_this_stage": list(TRAIN_SEEDS),
            "seed_123_reused_existing_checkpoint_at_step": MAX_STEPS,
            "seed_123_physical_diagnostic_training_reached_step": 50_000,
            "seed_123_post_budget_history_excluded_from_selection_and_plots": True,
            "parallel_seeds": MAX_PARALLEL_SEEDS,
            "resume_step": RESUME_STEP,
            "checkpoint_interval": CHECKPOINT_INTERVAL,
            "checkpoint_evaluation_interval": EVAL_INTERVAL,
            "checkpoint_evaluation_episodes": CHECKPOINT_EVAL_EPISODES,
            "selection_start_step": SELECTION_START_STEP,
            "selection_end_step": MAX_STEPS,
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
            "pre_finalization_archive": str(archive_root),
            "config_path": str(config_path),
        },
    )


def write_final_timing_summary(output_root: Path, archive_root: Path) -> None:
    rows = []
    seed123_timing_path = (
        archive_root / "seed_123" / "timing_0_to_50000_probe.json"
    )
    if seed123_timing_path.is_file():
        seed123 = load_json(seed123_timing_path)
        rows.append(
            {
                "seed": 123,
                "final_analysis_budget_steps": MAX_STEPS,
                "physical_training_completed_steps": 50_000,
                "timing_scope": "physical_seed123_budget_selection_probe_through_50k",
                "combined_train_wall_time_sec": seed123.get(
                    "combined_train_wall_time_sec"
                ),
                "combined_checkpoint_eval_wall_time_sec": seed123.get(
                    "combined_checkpoint_eval_wall_time_sec"
                ),
                "combined_phase_wall_time_sec": seed123.get(
                    "combined_phase_wall_time_sec"
                ),
            }
        )

    for seed in TRAIN_SEEDS:
        prior = load_json(
            archive_root / f"seed_{seed}" / "timing_0_to_30000.json"
        )
        continuation = load_json(output_root / f"seed_{seed}" / "timing.json")
        combined = {
            "seed": seed,
            "start_step": 0,
            "completed_train_steps": MAX_STEPS,
            "phases": [
                *prior.get("phases", []),
                {"name": "continuation_30000_to_40000", **continuation},
            ],
            "combined_train_wall_time_sec": float(
                prior.get("combined_train_wall_time_sec", 0.0)
            ) + float(continuation.get("train_wall_time_sec", 0.0)),
            "combined_checkpoint_eval_wall_time_sec": float(
                prior.get("combined_checkpoint_eval_wall_time_sec", 0.0)
            ) + float(continuation.get("eval_wall_time_sec", 0.0)),
            "combined_phase_wall_time_sec": float(
                prior.get("combined_phase_wall_time_sec", 0.0)
            ) + float(continuation.get("total_wall_time_sec", 0.0)),
            "note": "Excludes the separate final 200-episode reevaluation.",
        }
        write_json(
            output_root / f"seed_{seed}" / "timing_0_to_40000.json", combined
        )
        rows.append(
            {
                "seed": seed,
                "final_analysis_budget_steps": MAX_STEPS,
                "physical_training_completed_steps": MAX_STEPS,
                "timing_scope": "exact_training_and_checkpoint_evaluation_through_40k",
                "combined_train_wall_time_sec": combined[
                    "combined_train_wall_time_sec"
                ],
                "combined_checkpoint_eval_wall_time_sec": combined[
                    "combined_checkpoint_eval_wall_time_sec"
                ],
                "combined_phase_wall_time_sec": combined[
                    "combined_phase_wall_time_sec"
                ],
            }
        )
    write_json(
        output_root / "timing_final_40k_summary.json",
        {
            "final_analysis_budget_steps": MAX_STEPS,
            "seed_123_timing_caveat": (
                "Seed 123 was physically trained to 50k for budget selection, so "
                "an exact isolated 0-to-40k wall time was not recorded. Its final "
                "checkpoint selection and plots are nevertheless capped at 40k."
            ),
            "per_seed": rows,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Finalize the DT M40/Cs1000 study at 40k: reuse seed 123, continue "
            "only seeds 234 and 345, then select and reevaluate all three."
        )
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse completed 40k histories and redo selection/evaluation/plots.",
    )
    parser.add_argument("--tqdm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    output_root = (
        args.output_root
        or repo_root
        / "Seed runs"
        / "new_runs"
        / "gamma_v3_cs1000"
        / "M40"
        / "plausible_mix_dt"
    ).resolve()
    config_path = (
        repo_root
        / "configs"
        / "generated"
        / "M40_gamma_v3_cs1000_dt_40k_continuation.json"
    )
    training_commands = build_training_commands(
        repo_root, config_path, output_root, args.tqdm
    )
    final_pipeline_command = build_final_pipeline_command(
        repo_root, config_path, output_root, args.tqdm
    )
    plot_command = build_plot_command(repo_root, output_root)

    print(f"[REPO] {repo_root}", flush=True)
    print(f"[OUTPUT] {output_root}", flush=True)
    print(
        "[PLAN] Reuse seed 123 at the final 40k budget; train only seeds 234 "
        "and 345 sequentially from 30k to 40k; cap selection and plots at 40k; "
        "then evaluate all three selected checkpoints on seeds 60000-60199.",
        flush=True,
    )
    if args.dry_run:
        if not args.skip_train:
            for command in training_commands:
                print("[CMD]", subprocess.list2cmdline(command), flush=True)
        print("[CMD]", subprocess.list2cmdline(final_pipeline_command), flush=True)
        print("[CMD]", subprocess.list2cmdline(plot_command), flush=True)
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this 40k finalization")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
    verify_inputs(output_root, skip_train=args.skip_train)
    archive_root = output_root / "finalization_archive" / "before_final_40k"
    if not args.skip_train:
        archive_root = archive_pre_finalization(output_root)
    elif not archive_root.is_dir():
        raise FileNotFoundError(f"Pre-finalization archive is missing: {archive_root}")

    config_path = prepare_config(repo_root, sys.executable)
    write_protocol(output_root, config_path, archive_root)
    if not args.skip_train:
        for seed, command in zip(TRAIN_SEEDS, training_commands):
            print(f"[SEED {seed}] continuing 30k to 40k", flush=True)
            run(command, repo_root)
    verify_inputs(output_root, skip_train=True)
    run(final_pipeline_command, repo_root)
    run(plot_command, repo_root)
    write_final_timing_summary(output_root, archive_root)
    print(f"[DONE] {output_root / 'summary_multiseed.json'}", flush=True)


if __name__ == "__main__":
    main()
