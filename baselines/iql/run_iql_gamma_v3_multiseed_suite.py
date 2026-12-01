"""Complete a selected gamma-v3 IQL suite for one or more training seeds.

The launcher validates every DT dataset before starting training.  It reuses
seed results already recorded in each study's summary.json, trains only the
missing requested seeds, and rewrites each summary with the combined results.
This lets the original seed-123 suite be extended without retraining it; a
study with no existing summary (for example, a newly copied dataset) runs all
requested seeds.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from run_iql_gamma_v3_comparison import summarize
from scripts.gamma_v3_experiment import (
    environment_name,
    parse_csv,
    prepare_study,
    write_json,
)


DEFAULT_STUDIES = tuple(
    (machine_type, setup_cost, num_machines, mode)
    for machine_type in ("homogeneous", "heterogeneous")
    for setup_cost in (5, 25)
    for num_machines in (20, 40)
    for mode in ("plausible", "threshold")
)

IDENTITY_FIELDS = (
    "method",
    "environment",
    "machine_type",
    "setup_cost_per_machine",
    "num_machines",
    "mode",
)


def output_dir(
    comparison_root: Path,
    machine_type: str,
    setup_cost: int,
    num_machines: int,
    mode: str,
) -> Path:
    env_name = environment_name(machine_type, setup_cost, num_machines)
    return comparison_root / env_name / f"M{num_machines}" / mode / "iql"


def protocol(args: argparse.Namespace) -> dict:
    return {
        "max_steps": args.max_steps,
        "eval_interval": args.eval_interval,
        "eval_episodes": args.eval_episodes,
        "reeval_episodes": args.reeval_episodes,
        "reeval_seed": args.reeval_seed,
        "selection_start_step": args.selection_start_step,
        "batch_size": args.batch_size,
        "expectile": args.expectile,
        "temperature": args.temperature,
        "fixed_eval_seed": args.fixed_eval_seed,
    }


def expected_record(
    study,
    machine_type: str,
    setup_cost: int,
    num_machines: int,
    mode: str,
    seeds: list[int],
    args: argparse.Namespace,
) -> dict:
    return {
        "method": "IQL",
        "environment": study.env_name,
        "machine_type": machine_type,
        "setup_cost_per_machine": setup_cost,
        "num_machines": num_machines,
        "mode": mode,
        "dataset_path": str(study.dataset_path),
        "metadata_path": str(study.metadata_path),
        "training_seeds": seeds,
        **protocol(args),
    }


def load_reusable_rows(
    summary_path: Path,
    expected: dict,
    requested_seeds: list[int],
    args: argparse.Namespace,
) -> tuple[dict[int, dict], dict | None]:
    if not summary_path.is_file():
        return {}, None

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    mismatches = [
        key for key in IDENTITY_FIELDS if summary.get(key) != expected[key]
    ]
    required_protocol = {
        "reevaluation_episodes": args.reeval_episodes,
        "reevaluation_seed": args.reeval_seed,
        "checkpoint_selection_start_step": args.selection_start_step,
    }
    mismatches.extend(
        key for key, value in required_protocol.items()
        if summary.get(key) != value
    )
    # Newer summaries record the full protocol.  Older seed-123 summaries do
    # not, so validate every available field while retaining compatibility.
    mismatches.extend(
        key for key, value in protocol(args).items()
        if key in summary and summary[key] != value
    )
    if mismatches:
        raise ValueError(
            f"Cannot reuse {summary_path}; mismatched fields: "
            + ", ".join(sorted(set(mismatches)))
        )

    rows: dict[int, dict] = {}
    for row in summary.get("per_seed", []):
        seed = int(row["seed"])
        if seed in rows:
            raise ValueError(f"Duplicate seed {seed} in {summary_path}")
        rows[seed] = row
    extra = sorted(set(rows) - set(requested_seeds))
    if extra:
        raise ValueError(
            f"{summary_path} contains seeds not requested by this run: {extra}"
        )
    return rows, summary


def comparison_command(
    repo_root: Path,
    dt_repo: Path,
    machine_type: str,
    setup_cost: int,
    num_machines: int,
    mode: str,
    missing_seeds: list[int],
    args: argparse.Namespace,
) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "run_iql_gamma_v3_comparison.py"),
        "--dt_repo", str(dt_repo),
        "--machine_types", machine_type,
        "--setup_cost_per_machine", str(setup_cost),
        "--num_machines", str(num_machines),
        "--modes", mode,
        "--num_episodes", str(args.num_episodes),
        "--horizon", str(args.horizon),
        "--discount", str(args.discount),
        "--dataset_seed", str(args.dataset_seed),
        "--seeds", ",".join(str(seed) for seed in missing_seeds),
        "--max_steps", str(args.max_steps),
        "--selection_start_step", str(args.selection_start_step),
        "--eval_interval", str(args.eval_interval),
        "--eval_episodes", str(args.eval_episodes),
        "--reeval_episodes", str(args.reeval_episodes),
        "--reeval_seed", str(args.reeval_seed),
        "--batch_size", str(args.batch_size),
        "--expectile", str(args.expectile),
        "--temperature", str(args.temperature),
        "--skip_suite_summary",
    ]
    if args.fixed_eval_seed is not None:
        command.extend(("--fixed_eval_seed", str(args.fixed_eval_seed)))
    if args.tqdm:
        command.append("--tqdm")
    return command


def merge_summary(
    expected: dict,
    existing_rows: dict[int, dict],
    new_summary: dict,
    requested_seeds: list[int],
    args: argparse.Namespace,
) -> dict:
    rows = dict(existing_rows)
    for row in new_summary.get("per_seed", []):
        rows[int(row["seed"])] = row
    missing = sorted(set(requested_seeds) - set(rows))
    if missing:
        raise ValueError(f"Training returned no result for seeds: {missing}")
    ordered_rows = [rows[seed] for seed in requested_seeds]
    costs = [float(row["discounted_cost"]) for row in ordered_rows]
    return {
        **expected,
        "reevaluation_episodes": args.reeval_episodes,
        "reevaluation_seed": args.reeval_seed,
        "checkpoint_selection_start_step": args.selection_start_step,
        "per_seed": ordered_rows,
        "discounted_cost_across_seeds": summarize(costs),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt_repo", default="../dt_machine")
    parser.add_argument("--seeds", default="123,234,345")
    parser.add_argument("--machine_types", default="homogeneous,heterogeneous")
    parser.add_argument("--setup_cost_per_machine", default="5,25")
    parser.add_argument("--num_machines", default="20,40")
    parser.add_argument("--modes", default="plausible,threshold")
    parser.add_argument("--num_episodes", type=int, default=20000)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--dataset_seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=100000)
    parser.add_argument("--selection_start_step", type=int, default=80000)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--eval_episodes", type=int, default=25)
    parser.add_argument("--fixed_eval_seed", type=int)
    parser.add_argument("--reeval_episodes", type=int, default=200)
    parser.add_argument("--reeval_seed", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument(
        "--preflight_only",
        action="store_true",
        help="Validate all selected datasets and exit without training.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate datasets and print the seed plan without training.",
    )
    parser.add_argument("--tqdm", action="store_true")
    return parser


def selected_studies(args: argparse.Namespace) -> tuple[tuple[str, int, int, str], ...]:
    machine_types = parse_csv(args.machine_types)
    setup_costs = parse_csv(args.setup_cost_per_machine, int)
    machine_counts = parse_csv(args.num_machines, int)
    modes = parse_csv(args.modes)
    studies = tuple(
        (machine_type, setup_cost, num_machines, mode)
        for machine_type in machine_types
        for setup_cost in setup_costs
        for num_machines in machine_counts
        for mode in modes
    )
    for machine_type, setup_cost, num_machines, mode in studies:
        environment_name(machine_type, setup_cost, num_machines)
        if mode not in {"plausible", "threshold"}:
            raise ValueError(f"Unsupported dataset mode: {mode}")
    return studies


def suite_summary_path(
    comparison_root: Path,
    studies: tuple[tuple[str, int, int, str], ...],
) -> Path:
    if studies == DEFAULT_STUDIES:
        return comparison_root / "iql_suite_summary.json"
    machine_types = "-".join(dict.fromkeys(study[0] for study in studies))
    setup_costs = "-".join(str(value) for value in dict.fromkeys(study[1] for study in studies))
    machine_counts = "-".join(str(value) for value in dict.fromkeys(study[2] for study in studies))
    modes = "-".join(dict.fromkeys(study[3] for study in studies))
    filename = (
        f"iql_suite_summary_types-{machine_types}_cs-{setup_costs}_"
        f"m-{machine_counts}_modes-{modes}.json"
    )
    return comparison_root / filename


def main() -> int:
    args = build_parser().parse_args()
    seeds = parse_csv(args.seeds, int)
    studies = selected_studies(args)
    if len(seeds) != len(set(seeds)):
        raise ValueError("--seeds contains duplicates")
    if args.selection_start_step < 0 or args.selection_start_step > args.max_steps:
        raise ValueError("selection_start_step must be within the training budget")

    repo_root = Path(__file__).resolve().parent
    dt_repo = (repo_root / args.dt_repo).resolve()
    comparison_root = repo_root / "Seed runs" / "gamma_v3_comparison"
    summary_path = suite_summary_path(comparison_root, studies)

    prepared = {}
    missing_datasets = []
    print(f"[PREFLIGHT] Validating {len(studies)} studies under {dt_repo}", flush=True)
    for study_key in studies:
        try:
            prepared[study_key] = prepare_study(
                repo_root,
                dt_repo,
                *study_key,
                args.num_episodes,
                args.horizon,
                args.discount,
                args.dataset_seed,
            )
        except FileNotFoundError as error:
            missing_datasets.append(str(error))
    if missing_datasets:
        print("[PREFLIGHT FAILED] All selected datasets are required:", flush=True)
        for error in missing_datasets:
            print(f"  - {error}", flush=True)
        return 2
    print(
        f"[PREFLIGHT] All {len(studies)} datasets and metadata files are valid.",
        flush=True,
    )

    plans = []
    scheduled_runs = 0
    for study_key in studies:
        machine_type, setup_cost, num_machines, mode = study_key
        study = prepared[study_key]
        destination = output_dir(comparison_root, *study_key)
        expected = expected_record(
            study, *study_key, seeds, args,
        )
        existing_rows, _ = load_reusable_rows(
            destination / "summary.json", expected, seeds, args,
        )
        missing_seeds = [seed for seed in seeds if seed not in existing_rows]
        plans.append((study_key, study, destination, expected, existing_rows, missing_seeds))
        scheduled_runs += len(missing_seeds)
        print(
            f"[PLAN] {study.env_name} M{num_machines} {mode}: "
            f"reuse={sorted(existing_rows)} train={missing_seeds}",
            flush=True,
        )
    print(
        f"[PLAN] {scheduled_runs} seed runs remain across {len(studies)} studies.",
        flush=True,
    )
    if args.preflight_only or args.dry_run:
        print("[STOP] No training started.", flush=True)
        return 0

    suite_rows = []
    for study_key, study, destination, expected, existing_rows, missing_seeds in plans:
        machine_type, setup_cost, num_machines, mode = study_key
        if missing_seeds:
            command = comparison_command(
                repo_root,
                dt_repo,
                machine_type,
                setup_cost,
                num_machines,
                mode,
                missing_seeds,
                args,
            )
            print("[CMD] " + subprocess.list2cmdline(command), flush=True)
            subprocess.run(command, cwd=repo_root, check=True)
            new_summary = json.loads(
                (destination / "summary.json").read_text(encoding="utf-8")
            )
            combined = merge_summary(
                expected, existing_rows, new_summary, seeds, args,
            )
            write_json(destination / "summary.json", combined)
            write_json(destination / "experiment_spec.json", expected)
        else:
            combined = json.loads(
                (destination / "summary.json").read_text(encoding="utf-8")
            )
        suite_rows.append(combined)
        write_json(
            summary_path,
            {"method": "IQL", "training_seeds": seeds, "studies": suite_rows},
        )
        print(
            f"[COMPLETE] {study.env_name} M{num_machines} {mode}: seeds={seeds}",
            flush=True,
        )

    print(
        f"[SUMMARY] {summary_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
