from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from scripts.gamma_v3_experiment import (
    dataset_files,
    environment_name,
    parse_csv,
    prepare_study,
    write_json,
)


def run(command: list[str], repo_root: Path) -> None:
    print("[CMD]", " ".join(command), flush=True)
    subprocess.run(command, cwd=repo_root, check=True)


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.mean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
    }


def load_completed_summary(
    output_root: Path, seeds: list[int], expected: dict | None = None
) -> dict | None:
    summary_path = output_root / "summary.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    completed_seeds = sorted(int(row["seed"]) for row in summary.get("per_seed", []))
    if expected is not None:
        mismatches = [
            key for key, value in expected.items() if summary.get(key) != value
        ]
        if completed_seeds != sorted(seeds) or mismatches:
            raise ValueError(
                f"Existing tagged run has different settings: {summary_path}; "
                f"mismatched fields: {mismatches or ['training_seeds']}"
            )
    return summary if completed_seeds == sorted(seeds) else None


def write_missing_log(
    path: Path,
    dt_repo: Path,
    missing_studies: list[dict],
) -> None:
    write_json(path, {
        "method": "IQL",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "dt_repo": str(dt_repo),
        "missing_count": len(missing_studies),
        "missing_studies": missing_studies,
    })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run IQL on the exact gamma-v3 datasets used by DT."
    )
    parser.add_argument("--dt_repo", default="../dt_machine")
    parser.add_argument("--machine_types", default="homogeneous,heterogeneous")
    parser.add_argument("--setup_cost_per_machine", default="5,25")
    parser.add_argument("--num_machines", default="20,40")
    parser.add_argument("--modes", default="plausible,threshold")
    parser.add_argument("--num_episodes", type=int, default=20000)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--dataset_seed", type=int, default=42)
    parser.add_argument("--seeds", default="123")
    parser.add_argument("--max_steps", type=int, default=100000)
    parser.add_argument("--selection_start_step", type=int, default=80000)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--eval_episodes", type=int, default=25)
    parser.add_argument("--reeval_episodes", type=int, default=200)
    parser.add_argument("--reeval_seed", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--fixed_eval_seed", type=int)
    parser.add_argument("--run_tag", default="",
                        help="Optional subdirectory under gamma_v3_comparison for an isolated run.")
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument(
        "--skip_suite_summary",
        action="store_true",
        help="Do not rewrite the shared suite summary (used by suite launchers).",
    )
    parser.add_argument("--skip_missing_datasets", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tqdm", action="store_true")
    args = parser.parse_args()

    if args.run_tag and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_tag):
        parser.error("--run_tag must contain only letters, digits, underscores, or hyphens")
    if args.selection_start_step > args.max_steps:
        raise ValueError("selection_start_step cannot exceed max_steps")
    repo_root = Path(__file__).resolve().parent
    dt_repo = (repo_root / args.dt_repo).resolve()
    machine_types = parse_csv(args.machine_types)
    setup_costs = parse_csv(args.setup_cost_per_machine, int)
    machine_counts = parse_csv(args.num_machines, int)
    modes = parse_csv(args.modes)
    seeds = parse_csv(args.seeds, int)
    run_settings = {
        "temperature": args.temperature,
        "expectile": args.expectile,
        "fixed_eval_seed": args.fixed_eval_seed,
        "max_steps": args.max_steps,
        "eval_interval": args.eval_interval,
        "eval_episodes": args.eval_episodes,
        "reeval_episodes": args.reeval_episodes,
        "reeval_seed": args.reeval_seed,
        "selection_start_step": args.selection_start_step,
        "batch_size": args.batch_size,
    }
    suite_rows = []
    comparison_root = repo_root / "Seed runs" / "gamma_v3_comparison"
    if args.run_tag:
        comparison_root = comparison_root / args.run_tag
    missing_log_path = comparison_root / "iql_missing_datasets.json"
    missing_studies = []
    write_missing_log(missing_log_path, dt_repo, missing_studies)

    for machine_type in machine_types:
        for setup_cost in setup_costs:
            for num_machines in machine_counts:
                for mode in modes:
                    env_name = environment_name(machine_type, setup_cost, num_machines)
                    output_root = (
                        comparison_root / env_name / f"M{num_machines}" / mode / "iql"
                    )
                    if args.resume:
                        completed = load_completed_summary(
                            output_root, seeds,
                            run_settings if args.run_tag else None,
                        )
                        if completed is not None:
                            print(f"[RESUME] already complete: {output_root}", flush=True)
                            suite_rows.append(completed)
                            continue

                    try:
                        study = prepare_study(
                            repo_root,
                            dt_repo,
                            machine_type,
                            setup_cost,
                            num_machines,
                            mode,
                            args.num_episodes,
                            args.horizon,
                            args.discount,
                            args.dataset_seed,
                        )
                    except FileNotFoundError as error:
                        if not args.skip_missing_datasets:
                            raise
                        dataset_path, metadata_path = dataset_files(
                            dt_repo, env_name, num_machines, mode, args.num_episodes
                        )
                        missing_paths = [
                            str(path.resolve())
                            for path in (dataset_path, metadata_path)
                            if not path.exists()
                        ]
                        missing_studies.append({
                            "machine_type": machine_type,
                            "setup_cost_per_machine": setup_cost,
                            "num_machines": num_machines,
                            "mode": mode,
                            "environment": env_name,
                            "dataset_path": str(dataset_path.resolve()),
                            "metadata_path": str(metadata_path.resolve()),
                            "missing_paths": missing_paths,
                            "reason": str(error),
                        })
                        write_missing_log(missing_log_path, dt_repo, missing_studies)
                        print(f"[SKIP MISSING] {env_name} M{num_machines} {mode}", flush=True)
                        continue
                    prep = {
                        "method": "IQL",
                        "environment": study.env_name,
                        "machine_type": machine_type,
                        "setup_cost_per_machine": setup_cost,
                        "num_machines": num_machines,
                        "mode": mode,
                        "dataset_path": str(study.dataset_path),
                        "metadata_path": str(study.metadata_path),
                        "training_seeds": seeds,
                        **run_settings,
                    }
                    write_json(output_root / "experiment_spec.json", prep)
                    if args.prepare_only:
                        print(f"[PREPARED] {output_root}", flush=True)
                        continue

                    seed_rows = []
                    for seed in seeds:
                        run_dir = output_root / f"seed_{seed}"
                        if not args.skip_train:
                            command = [
                                sys.executable,
                                str(repo_root / "train_gamma_v3_iql.py"),
                                f"--dataset_path={study.dataset_path}",
                                "--config", str(repo_root.parents[1] / "configs" / "iql" / "machine_config.py"),
                                f"--save_dir={run_dir}",
                                f"--seed={seed}",
                                f"--env_name={study.env_name}",
                                f"--num_machines={num_machines}",
                                f"--horizon={args.horizon}",
                                f"--max_steps={args.max_steps}",
                                f"--eval_interval={args.eval_interval}",
                                f"--checkpoint_interval={args.eval_interval}",
                                "--log_interval=500",
                                f"--eval_episodes={args.eval_episodes}",
                                f"--batch_size={args.batch_size}",
                                f"--discount={args.discount}",
                                f"--expectile={args.expectile}",
                                f"--temperature={args.temperature}",
                                *([f"--fixed_eval_seed={args.fixed_eval_seed}"]
                                  if args.fixed_eval_seed is not None else []),
                                f"--policy_path={study.policy_path}",
                                "--extra_policy_paths=" + ",".join(
                                    str(path) for path in study.extra_policy_paths
                                ),
                                "--disable_tensorboard=true",
                                f"--tqdm={'true' if args.tqdm else 'false'}",
                            ]
                            run(command, repo_root)

                        eval_json = run_dir / f"{seed}_eval.json"
                        selection_json = run_dir / "selected_checkpoint.json"
                        run([
                            sys.executable,
                            str(repo_root / "scripts" / "select_iql_checkpoint.py"),
                            "--eval_json", str(eval_json),
                            "--output_json", str(selection_json),
                            "--min_step", str(args.selection_start_step),
                            "--metric", "cost",
                        ], repo_root)
                        selection = json.loads(selection_json.read_text(encoding="utf-8"))
                        reeval_json = run_dir / f"reeval_{args.reeval_episodes}.json"
                        run([
                            sys.executable,
                            str(repo_root / "evaluate_gamma_v3_iql.py"),
                            "--checkpoint_dir", selection["selected_checkpoint_dir"],
                            "--env_name", study.env_name,
                            "--num_machines", str(num_machines),
                            "--horizon", str(args.horizon),
                            "--episodes", str(args.reeval_episodes),
                            "--discount", str(args.discount),
                            "--seed", str(args.reeval_seed),
                            "--policy_path", str(study.policy_path),
                            "--extra_policy_paths",
                            *[str(path) for path in study.extra_policy_paths],
                            "--expectile", str(args.expectile),
                            "--temperature", str(args.temperature),
                            "--output_json", str(reeval_json),
                        ], repo_root)
                        result = json.loads(reeval_json.read_text(encoding="utf-8"))
                        seed_rows.append({
                            "seed": seed,
                            "selected_step": int(selection["selected_step"]),
                            "discounted_cost": float(result["discounted_cost"]),
                            "episode_cost_std": float(result["discounted_cost_std"]),
                            "corrections": float(result.get("corrections", 0.0)),
                            "raw_invalid_action_rate": float(
                                result.get("raw_invalid_action_rate", 0.0)
                            ),
                        })

                    costs = [row["discounted_cost"] for row in seed_rows]
                    summary = {
                        **prep,
                        "reevaluation_episodes": args.reeval_episodes,
                        "reevaluation_seed": args.reeval_seed,
                        "checkpoint_selection_start_step": args.selection_start_step,
                        "per_seed": seed_rows,
                        "discounted_cost_across_seeds": summarize(costs),
                    }
                    write_json(output_root / "summary.json", summary)
                    suite_rows.append(summary)

    if suite_rows and not args.skip_suite_summary:
        write_json(
            comparison_root / "iql_suite_summary.json",
            {"method": "IQL", "studies": suite_rows},
        )
    write_missing_log(missing_log_path, dt_repo, missing_studies)


if __name__ == "__main__":
    main()
