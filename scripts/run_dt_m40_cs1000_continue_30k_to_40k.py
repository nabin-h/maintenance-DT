from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_dt_m40_cs1000_20k_original_schedule import (
    prepare_config as prepare_original_20k_config,
)
from scripts.run_dt_m40_cs1000_continue_20k_to_30k import (
    SEEDS,
    archive_pre_continuation_results,
    run,
    verify_resume_inputs,
)


RESUME_STEP = 30_000
MAX_STEPS = 40_000
MAX_PARALLEL_SEEDS = 1
EVAL_INTERVAL = 500
CHECKPOINT_INTERVAL = 500
CHECKPOINT_EVAL_EPISODES = 25
REEVAL_EPISODES = 200
FRESH_REEVAL_SEED = 60_000
SELECTION_START_STEP = 20_000
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
WARMUP_STEPS = 2_000
LR_SCHEDULE = "warmup_constant"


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


def prepare_config(repo_root: Path, python: str) -> Path:
    generated = repo_root / "configs" / "generated"
    source_candidates = (
        generated / "M40_gamma_v3_cs1000_dt_30k_continuation.json",
        generated / "M40_gamma_v3_cs1000_dt_20k_original_schedule.json",
    )
    source_path = next((path for path in source_candidates if path.is_file()), None)
    if source_path is None:
        print(
            "[CONFIG] Prior generated config is absent; rebuilding the deterministic "
            "20k base config.",
            flush=True,
        )
        source_path = prepare_original_20k_config(repo_root, python)

    with source_path.open("r", encoding="utf-8") as handle:
        config = apply_continuation_protocol(json.load(handle))

    config_path = generated / "M40_gamma_v3_cs1000_dt_40k_continuation.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"[CONFIG] {config_path}", flush=True)
    return config_path


def verify_30k_timing_history(output_root: Path) -> None:
    missing = [
        output_root / f"seed_{seed}" / "timing_0_to_30000.json"
        for seed in SEEDS
        if not (output_root / f"seed_{seed}" / "timing_0_to_30000.json").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Cannot preserve the complete timing history because these files are "
            "missing:\n  " + "\n  ".join(str(path) for path in missing)
        )


def write_protocol_manifest(
    output_root: Path,
    config_path: Path,
    archive_root: Path,
) -> None:
    manifest = {
        "experiment": "DT homogeneous gamma-v3 M40 Cs1000, 30k-to-40k continuation",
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
        "evaluation_seed_note": (
            "Seed magnitude has no quality meaning. The 60000 block is used only "
            "as a distinct, non-overlapping identifier after the 20000 and 50000 "
            "blocks became development evidence."
        ),
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "lr_schedule": LR_SCHEDULE,
        "warmup_steps": WARMUP_STEPS,
        "scheduler_resume": "aligned_to_global_step_without_restarting_warmup",
        "training_dropout": 0.1,
        "rollout_evaluation_mode": "eval_dropout_disabled",
        "continuation_rng_note": (
            "The legacy checkpoint stores model, optimizer, and step but not the "
            "minibatch RNG state. Continuation restores parameters and AdamW "
            "moments, then starts a deterministic minibatch stream from the same "
            "training seed."
        ),
        "pre_continuation_archive": str(archive_root),
        "config_path": str(config_path),
        "progress_metric": "discounted_return",
        "fixed_stopping_rule": (
            "Stop at 40000 updates for every seed; do not extend the budget again "
            "based on the resulting evaluation values."
        ),
    }
    (output_root / "experiment_protocol.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def write_combined_timing(output_root: Path, archive_root: Path) -> None:
    rows = []
    for seed in SEEDS:
        prior_path = archive_root / f"seed_{seed}" / "timing_0_to_30000.json"
        continuation_path = output_root / f"seed_{seed}" / "timing.json"
        if not prior_path.is_file() or not continuation_path.is_file():
            continue
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        continuation = json.loads(continuation_path.read_text(encoding="utf-8"))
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
            )
            + float(continuation.get("train_wall_time_sec", 0.0)),
            "combined_checkpoint_eval_wall_time_sec": float(
                prior.get("combined_checkpoint_eval_wall_time_sec", 0.0)
            )
            + float(continuation.get("eval_wall_time_sec", 0.0)),
            "combined_phase_wall_time_sec": float(
                prior.get("combined_phase_wall_time_sec", 0.0)
            )
            + float(continuation.get("total_wall_time_sec", 0.0)),
            "note": (
                "Combined phase time excludes the separate selected-checkpoint "
                "200-episode reevaluations run by the pipeline."
            ),
        }
        destination = output_root / f"seed_{seed}" / "timing_0_to_40000.json"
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
    (output_root / "timing_0_to_40000_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Continue the three homogeneous gamma-v3 M40/Cs1000 DT seeds "
            "sequentially from 30k to the fixed 40k ceiling, then reselect and "
            "evaluate on a fresh 200-episode seed block."
        )
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help=(
            "Existing 30k result directory. Defaults to Seed "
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
        help="Reuse completed 40k histories and redo selection, reevaluation, and plots.",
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
        / "M40_gamma_v3_cs1000_dt_40k_continuation.json"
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
        "[PLAN] Resume seeds 123, 234, and 345 sequentially at step 30,000; "
        "continue to the fixed 40,000-step ceiling; save and run 25-episode "
        "dropout-off evaluations every 500 updates; select from steps "
        "20,000-40,000; reevaluate the selected checkpoint on fresh environment "
        "seeds 60,000-60,199.",
        flush=True,
    )
    if args.dry_run:
        print("[CONFIG] generated from the existing deterministic base config", flush=True)
        print("[CMD]", subprocess.list2cmdline(pipeline_command), flush=True)
        print("[CMD]", subprocess.list2cmdline(plot_command), flush=True)
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this three-seed continuation")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)

    verify_resume_inputs(output_root, MAX_STEPS if args.skip_train else RESUME_STEP)
    if not args.skip_train:
        verify_30k_timing_history(output_root)
        archive_root = archive_pre_continuation_results(
            output_root,
            resume_step=RESUME_STEP,
        )
    elif not archive_root.is_dir():
        raise FileNotFoundError(f"Pre-continuation archive is missing: {archive_root}")

    config_path = prepare_config(repo_root, python)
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
