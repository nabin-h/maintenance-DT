import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import statistics
import subprocess
import sys
from pathlib import Path


def load_config(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_seeds(text: str):
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def build_train_command(
    repo_root: Path,
    config_path: Path,
    save_dir: Path,
    seed: int,
    show_progress: bool,
    resume_step: int | None = None,
):
    cmd = [
        sys.executable,
        str(repo_root / "train_dt_machine.py"),
        "--config",
        str(config_path),
        "--save_dir",
        str(save_dir),
        "--seed",
        str(seed),
    ]
    if show_progress:
        cmd.append("--tqdm")
    if resume_step is not None:
        checkpoint_dir = save_dir / "checkpoints" / f"step_{resume_step:07d}"
        cmd.extend(
            [
                "--resume_checkpoint_dir",
                str(checkpoint_dir),
                "--resume_step",
                str(resume_step),
            ]
        )
    return cmd


def build_select_command(
    repo_root: Path,
    run_dir: Path,
    seed: int,
    selection_start_step: int,
    val_loss_tolerance_frac: float,
    patience_evals: int,
    selection_end_step: int | None = None,
):
    command = [
        sys.executable,
        str(repo_root / "scripts" / "select_dt_checkpoint.py"),
        "--eval_json",
        str(run_dir / f"{seed}_eval.json"),
        "--loss_json",
        str(run_dir / f"{seed}_loss.json"),
        "--selection_start_step",
        str(selection_start_step),
        "--val_loss_tolerance_frac",
        str(val_loss_tolerance_frac),
        "--patience_evals",
        str(patience_evals),
        "--output_json",
        str(run_dir / "selected_checkpoint.json"),
    ]
    if selection_end_step is not None:
        command.extend(["--selection_end_step", str(selection_end_step)])
    return command


def build_reeval_command(
    repo_root: Path,
    config: dict,
    run_dir: Path,
    reeval_episodes: int,
    reeval_seed: int,
    show_progress: bool,
):
    selection_path = run_dir / "selected_checkpoint.json"
    with open(selection_path, "r", encoding="utf-8") as f:
        selection = json.load(f)
    checkpoint_dir = selection["selected_checkpoint_dir"]
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "evaluate_checkpoint.py"),
        "--checkpoint_dir",
        str(checkpoint_dir),
        "--output_json",
        str(run_dir / f"selected_checkpoint_eval_{reeval_episodes}.json"),
        "--env_name",
        str(config["env_name"]),
        "--num_machines",
        str(config["num_machines"]),
        "--horizon",
        str(config["horizon"]),
        "--eval_episodes",
        str(reeval_episodes),
        "--eval_seed",
        str(reeval_seed),
        "--eval_batch_size",
        str(config.get("reeval_batch_size", config.get("eval_batch_size", 1))),
        "--eval_env_workers",
        str(config.get("reeval_env_workers", config.get("eval_env_workers", 1))),
        "--discount",
        str(config["discount"]),
        "--desired_return",
        str(config["desired_return"]),
        "--state_scale",
        str(config["state_scale"]),
        "--return_scale",
        str(config["return_scale"]),
        "--n_embd",
        str(config["n_embd"]),
        "--n_head",
        str(config["n_head"]),
        "--n_block",
        str(config["n_block"]),
        "--context_len",
        str(config["context_len"]),
        "--dropout",
        str(config["dropout"]),
        "--policy_path",
        str(config["policy_path"]),
        "--device",
        str(config["device"]),
    ]
    if show_progress:
        cmd.append("--tqdm")
    if config.get("diagnostic_state") is not None:
        cmd.extend(["--diagnostic_state", str(config["diagnostic_state"])])
    return cmd + (
        ["--extra_policy_paths", *[item.strip() for item in str(config.get("extra_policy_paths", "")).split(",") if item.strip()]]
        if config.get("extra_policy_paths") else []
    )


def aggregate_results(
    output_root: Path,
    seeds,
    reeval_episodes: int,
    reeval_seed: int,
    config: dict,
    selection_start_step: int,
    selection_end_step: int | None,
):
    per_seed = []
    for seed in seeds:
        run_dir = output_root / f"seed_{seed}"
        with open(run_dir / "selected_checkpoint.json", "r", encoding="utf-8") as f:
            selection = json.load(f)
        with open(run_dir / f"selected_checkpoint_eval_{reeval_episodes}.json", "r", encoding="utf-8") as f:
            reeval = json.load(f)
        per_seed.append({
            "seed": int(seed),
            "selected_step": int(selection["selected_step"]),
            "selected_discounted_cost_100eval": float(selection["selected_discounted_cost"]),
            "selected_discounted_cost_training_eval": float(
                selection["selected_discounted_cost"]
            ),
            "selected_val_loss": selection.get("selected_val_loss"),
            "reeval_discounted_cost_mean": float(reeval["discounted_cost"]),
            "reeval_discounted_cost_std": float(reeval.get("discounted_cost_std", float("nan"))),
            "reeval_discounted_return_mean": float(reeval["discounted_return"]),
            "reeval_discounted_return_std": float(reeval.get("discounted_return_std", float("nan"))),
            "baseline_evaluations": reeval.get("baseline_evaluations", {}),
        })

    cost_means = [row["reeval_discounted_cost_mean"] for row in per_seed]
    return_means = [row["reeval_discounted_return_mean"] for row in per_seed]
    summary = {
        "num_seeds": len(per_seed),
        "seeds": [int(seed) for seed in seeds],
        "reevaluation_episodes": int(reeval_episodes),
        "reevaluation_seed": int(reeval_seed),
        "checkpoint_selection": {
            "start_step": int(selection_start_step),
            "end_step": (
                int(selection_end_step) if selection_end_step is not None else None
            ),
        },
        "training_configuration": {
            key: config.get(key)
            for key in (
                "max_steps",
                "eval_interval",
                "eval_steps",
                "checkpoint_interval",
                "eval_episodes",
                "eval_seed",
                "eval_batch_size",
                "eval_env_workers",
                "reeval_batch_size",
                "reeval_env_workers",
                "batch_size",
                "learning_rate",
                "min_learning_rate",
                "weight_decay",
                "lr_schedule",
                "warmup_steps",
                "context_len",
                "n_embd",
                "n_head",
                "n_block",
                "dropout",
            )
        },
        "metric_definition": (
            "For each seed, train to the fixed budget; among checkpoints inside "
            "the configured inclusive selection range, apply a patience-based "
            "late-stage stability anchor, "
            "then select the checkpoint with lowest discounted cost subject to "
            "validation loss being within the configured tolerance of the best "
            "late-stage validation loss; then re-evaluate that checkpoint with "
            f"{reeval_episodes} episodes. Reference policies are evaluated with the "
            "same episode count and random seed. Aggregate DT results across seeds "
            "using mean and sample std."
        ),
        "discounted_cost_mean_across_seeds": float(statistics.mean(cost_means)),
        "discounted_cost_std_across_seeds": float(statistics.stdev(cost_means)) if len(cost_means) > 1 else 0.0,
        "discounted_return_mean_across_seeds": float(statistics.mean(return_means)),
        "discounted_return_std_across_seeds": float(statistics.stdev(return_means)) if len(return_means) > 1 else 0.0,
        "per_seed": per_seed,
        "baseline_evaluations": (
            per_seed[0]["baseline_evaluations"] if per_seed else {}
        ),
    }
    with open(output_root / "summary_multiseed.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def run_seed_pipeline(
    repo_root: Path,
    config_path: Path,
    config: dict,
    output_root: Path,
    seed: int,
    args: argparse.Namespace,
) -> None:
    run_dir = output_root / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[SEED {seed}] run_dir={run_dir}", flush=True)

    if not args.skip_train:
        print(f"[SEED {seed}] training", flush=True)
        train_cmd = build_train_command(
            repo_root,
            config_path,
            run_dir,
            seed,
            args.tqdm,
            resume_step=args.resume_step,
        )
        subprocess.run(train_cmd, cwd=repo_root, check=True)

    print(f"[SEED {seed}] selecting checkpoint", flush=True)
    select_cmd = build_select_command(
        repo_root=repo_root,
        run_dir=run_dir,
        seed=seed,
        selection_start_step=args.selection_start_step,
        val_loss_tolerance_frac=args.val_loss_tolerance_frac,
        patience_evals=args.patience_evals,
        selection_end_step=args.selection_end_step,
    )
    subprocess.run(select_cmd, cwd=repo_root, check=True)

    if not args.skip_reeval:
        print(
            f"[SEED {seed}] reevaluating selected checkpoint with "
            f"{args.reeval_episodes} episodes",
            flush=True,
        )
        reeval_cmd = build_reeval_command(
            repo_root=repo_root,
            config=config,
            run_dir=run_dir,
            reeval_episodes=args.reeval_episodes,
            reeval_seed=args.reeval_seed,
            show_progress=args.tqdm,
        )
        subprocess.run(reeval_cmd, cwd=repo_root, check=True)
    print(f"[SEED {seed}] complete", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run DT multi-seed training, late-stage checkpoint selection, and large-rollout re-evaluation."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="123,234,345")
    parser.add_argument("--selection_start_step", type=int, default=15000)
    parser.add_argument(
        "--selection_end_step",
        type=int,
        help="Optional inclusive upper bound for checkpoint selection.",
    )
    parser.add_argument("--val_loss_tolerance_frac", type=float, default=0.05)
    parser.add_argument("--patience_evals", type=int, default=4)
    parser.add_argument("--reeval_episodes", type=int, default=1000)
    parser.add_argument("--reeval_seed", type=int, default=20000)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_reeval", action="store_true")
    parser.add_argument(
        "--resume_step",
        type=int,
        help=(
            "Resume every seed from its run-directory checkpoint at this step. "
            "The model and optimizer states are restored and the learning-rate "
            "scheduler remains aligned to the global training step."
        ),
    )
    parser.add_argument(
        "--max_parallel_seeds",
        type=int,
        default=1,
        help="Maximum seed pipelines to run concurrently (default: 1).",
    )
    parser.add_argument("--tqdm", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    seeds = parse_seeds(args.seeds)
    if args.max_parallel_seeds < 1:
        parser.error("--max_parallel_seeds must be at least 1")
    if (
        args.selection_end_step is not None
        and args.selection_end_step < args.selection_start_step
    ):
        parser.error("--selection_end_step must be at least --selection_start_step")
    if args.resume_step is not None:
        if args.resume_step < 1:
            parser.error("--resume_step must be positive")
        max_steps = int(config.get("max_steps", 0))
        if args.resume_step >= max_steps:
            parser.error("--resume_step must be smaller than config max_steps")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.resume_step is not None and not args.skip_train:
        missing = []
        for seed in seeds:
            checkpoint_dir = (
                output_root
                / f"seed_{seed}"
                / "checkpoints"
                / f"step_{args.resume_step:07d}"
            )
            for name in ("model.pt", "optimizer.pt", "training_state.pt"):
                if not (checkpoint_dir / name).is_file():
                    missing.append(str(checkpoint_dir / name))
        if missing:
            parser.error(
                "Cannot resume because checkpoint files are missing:\n  "
                + "\n  ".join(missing)
            )

    print(f"[JOB] config={config_path.name}")
    print(f"[JOB] output_root={output_root}")
    print(f"[JOB] seeds={seeds}")

    worker_count = min(args.max_parallel_seeds, len(seeds))
    if worker_count == 1:
        for seed in seeds:
            run_seed_pipeline(
                repo_root, config_path, config, output_root, seed, args
            )
    else:
        print(f"[JOB] running up to {worker_count} seeds concurrently", flush=True)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    run_seed_pipeline,
                    repo_root,
                    config_path,
                    config,
                    output_root,
                    seed,
                    args,
                ): seed
                for seed in seeds
            }
            for future in as_completed(futures):
                seed = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    raise RuntimeError(f"Seed {seed} pipeline failed") from exc

    if not args.skip_reeval:
        print("[JOB] aggregating results")
        aggregate_results(
            output_root,
            seeds,
            args.reeval_episodes,
            args.reeval_seed,
            config,
            args.selection_start_step,
            args.selection_end_step,
        )
        print(f"[JOB] summary written to {output_root / 'summary_multiseed.json'}")


if __name__ == "__main__":
    main()
