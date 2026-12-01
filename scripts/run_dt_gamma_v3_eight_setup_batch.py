from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_dt_multiseed_pipeline import aggregate_results  # noqa: E402


SEEDS = (123, 234, 345)
MAX_STEPS = 40_000
EVAL_INTERVAL = 500
CHECKPOINT_INTERVAL = 500
CHECKPOINT_EVAL_EPISODES = 25
SELECTION_START_STEP = 20_000
SELECTION_END_STEP = 40_000
REEVAL_EPISODES = 200
REEVAL_SEED = 60_000
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
WARMUP_STEPS = 2_000
LR_SCHEDULE = "warmup_constant"
CONTEXT_LENGTH = 64
EXPERIMENT_NAME = "dt_threshold_only_or_plausible_mix_40k_lr1e4_k64"


@dataclass(frozen=True)
class Setup:
    topology: str
    num_machines: int
    setup_cost_per_machine: int
    env_name: str

    def wrapper(self, dataset_family: str) -> str:
        suffix = "grouping" if dataset_family == "plausible_mix" else "threshold_only"
        return f"run_dt_gamma_v3_{self.topology}_{suffix}.py"

    def generated_config_name(self, dataset_family: str) -> str:
        suffix = "dt" if dataset_family == "plausible_mix" else "threshold_only_dt"
        return f"M{self.num_machines}_{self.env_name}_{suffix}.json"

    def batch_config_name(self, dataset_family: str) -> str:
        source = Path(self.generated_config_name(dataset_family))
        return f"{source.stem}_40k_constant.json"

    def relative_output_root(self, dataset_family: str) -> Path:
        if dataset_family == "plausible_mix":
            leaf = Path("plausible_mix_dt")
        else:
            leaf = Path("threshold_only_generalization") / "dt"
        return Path(self.env_name) / f"M{self.num_machines}" / leaf


SETUPS = (
    Setup("homogeneous", 20, 5, "gamma_v3_cs100"),
    Setup("homogeneous", 20, 25, "gamma_v3_cs500"),
    Setup("homogeneous", 40, 5, "gamma_v3_cs200"),
    Setup("homogeneous", 40, 25, "gamma_v3_cs1000"),
    Setup("heterogeneous", 20, 5, "gamma_v3_hetero_cs5n_m20"),
    Setup("heterogeneous", 20, 25, "gamma_v3_hetero_cs25n_m20"),
    Setup("heterogeneous", 40, 5, "gamma_v3_hetero_cs5n_m40"),
    Setup("heterogeneous", 40, 25, "gamma_v3_hetero_cs25n_m40"),
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*arguments: str) -> str | None:
    result = subprocess.run(
        ["git", *arguments],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


def collect_provenance(torch_module) -> dict:
    tracked_changes = git_value("status", "--short", "--untracked-files=no")
    cuda_available = bool(torch_module.cuda.is_available())
    return {
        "captured_at": utc_now(),
        "git": {
            "commit": git_value("rev-parse", "HEAD"),
            "branch": git_value("branch", "--show-current"),
            "tracked_worktree_dirty": bool(tracked_changes),
            "tracked_changes": (
                tracked_changes.splitlines() if tracked_changes else []
            ),
        },
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "torch_version": str(torch_module.__version__),
            "cuda_available": cuda_available,
            "torch_cuda_version": torch_module.version.cuda,
            "gpu": torch_module.cuda.get_device_name(0) if cuda_available else None,
        },
        "invocation": [sys.executable, *sys.argv],
    }


def freeze_json(path: Path, payload, label: str) -> None:
    if path.is_file():
        if load_json(path) != payload:
            raise RuntimeError(
                f"Refusing to mix results: existing {label} differs from the "
                f"current run: {path}"
            )
        return
    write_json(path, payload)


def print_command(command: list[str]) -> None:
    print("[CMD]", subprocess.list2cmdline(command), flush=True)


def run(command: list[str], repo_root: Path) -> None:
    print_command(command)
    subprocess.run(command, cwd=repo_root, check=True)


def apply_40k_protocol(base_config: dict) -> dict:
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
            "context_len": CONTEXT_LENGTH,
            "device": "cuda",
        }
    )
    for key in ("resume_checkpoint_dir", "resume_step", "restart_lr_on_resume"):
        config.pop(key, None)
    return config


def prepare_command(setup: Setup, dataset_family: str, python: str) -> list[str]:
    return [
        python,
        str(REPO_ROOT / "scripts" / setup.wrapper(dataset_family)),
        "--num_machines",
        str(setup.num_machines),
        "--setup_cost_per_machine",
        str(setup.setup_cost_per_machine),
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


def prepare_config(
    setup: Setup, dataset_family: str, python: str, dry_run: bool = False
) -> Path:
    command = prepare_command(setup, dataset_family, python)
    if dry_run:
        print_command(command)
        return REPO_ROOT / "configs" / "generated" / setup.batch_config_name(
            dataset_family
        )

    run(command, REPO_ROOT)
    generated = REPO_ROOT / "configs" / "generated"
    source = generated / setup.generated_config_name(dataset_family)
    if not source.is_file():
        raise FileNotFoundError(f"Expected generated config: {source}")
    target = generated / setup.batch_config_name(dataset_family)
    write_json(target, apply_40k_protocol(load_json(source)))
    print(f"[CONFIG] {target}", flush=True)
    return target


def seed_pipeline_command(
    config_path: Path,
    output_root: Path,
    seed: int,
    python: str,
    show_progress: bool,
) -> list[str]:
    command = [
        python,
        str(REPO_ROOT / "scripts" / "run_dt_multiseed_pipeline.py"),
        "--config",
        str(config_path),
        "--output_root",
        str(output_root),
        "--seeds",
        str(seed),
        "--selection_start_step",
        str(SELECTION_START_STEP),
        "--selection_end_step",
        str(SELECTION_END_STEP),
        "--val_loss_tolerance_frac",
        "0.05",
        "--patience_evals",
        "4",
        "--reeval_episodes",
        str(REEVAL_EPISODES),
        "--reeval_seed",
        str(REEVAL_SEED),
        "--max_parallel_seeds",
        "1",
    ]
    if show_progress:
        command.append("--tqdm")
    return command


def plot_command(output_root: Path, python: str) -> list[str]:
    return [
        python,
        str(REPO_ROOT / "scripts" / "plot_dt_multiseed_cost_curves.py"),
        "--output_root",
        str(output_root),
    ]


def seed_is_complete(output_root: Path, seed: int) -> bool:
    run_dir = output_root / f"seed_{seed}"
    paths = {
        "eval": run_dir / f"{seed}_eval.json",
        "loss": run_dir / f"{seed}_loss.json",
        "timing": run_dir / "timing.json",
        "selection": run_dir / "selected_checkpoint.json",
        "reevaluation": run_dir / f"selected_checkpoint_eval_{REEVAL_EPISODES}.json",
    }
    if any(not path.is_file() for path in paths.values()):
        return False
    try:
        timing = load_json(paths["timing"])
        selection = load_json(paths["selection"])
        reevaluation = load_json(paths["reevaluation"])
        selected_step = int(selection["selected_step"])
        checkpoint = run_dir / "checkpoints" / f"step_{selected_step:07d}"
        checkpoint_files = (
            checkpoint / "model.pt",
            checkpoint / "optimizer.pt",
            checkpoint / "training_state.pt",
        )
        return (
            int(timing["completed_train_steps"]) >= MAX_STEPS
            and timing.get("lr_schedule") == LR_SCHEDULE
            and math.isclose(
                float(timing.get("learning_rate", float("nan"))),
                LEARNING_RATE,
            )
            and math.isclose(
                float(timing.get("weight_decay", float("nan"))),
                WEIGHT_DECAY,
            )
            and int(timing.get("warmup_steps", -1)) == WARMUP_STEPS
            and int(timing.get("context_len", CONTEXT_LENGTH)) == CONTEXT_LENGTH
            and SELECTION_START_STEP <= selected_step <= SELECTION_END_STEP
            and int(selection.get("selection_end_step", SELECTION_END_STEP))
            == SELECTION_END_STEP
            and int(reevaluation["evaluation_seed"]) == REEVAL_SEED
            and all(path.is_file() for path in checkpoint_files)
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
        return False


def setup_is_complete(output_root: Path) -> bool:
    return all(seed_is_complete(output_root, seed) for seed in SEEDS)


def m40_cs1000_finalization_ready(output_root: Path) -> bool:
    required: list[Path] = []
    for seed in SEEDS:
        run_dir = output_root / f"seed_{seed}"
        step = MAX_STEPS if seed == 123 else 30_000
        checkpoint = run_dir / "checkpoints" / f"step_{step:07d}"
        required.extend(
            checkpoint / name
            for name in ("model.pt", "optimizer.pt", "training_state.pt")
        )
        required.extend(
            (
                run_dir / f"{seed}_eval.json",
                run_dir / f"{seed}_loss.json",
                run_dir / "timing_0_to_30000.json",
            )
        )
    return all(path.is_file() for path in required)


def fixed_protocol() -> dict:
    return {
        "seeds": list(SEEDS),
        "parallel_seeds": 1,
        "parallel_setups": 1,
        "max_steps": MAX_STEPS,
        "checkpoint_interval": CHECKPOINT_INTERVAL,
        "checkpoint_evaluation_interval": EVAL_INTERVAL,
        "checkpoint_evaluation_episodes": CHECKPOINT_EVAL_EPISODES,
        "selection_start_step": SELECTION_START_STEP,
        "selection_end_step": SELECTION_END_STEP,
        "selected_checkpoint_reevaluation_episodes": REEVAL_EPISODES,
        "selected_checkpoint_reevaluation_seed": REEVAL_SEED,
        "fresh_final_evaluation_seed_block": [
            REEVAL_SEED,
            REEVAL_SEED + REEVAL_EPISODES - 1,
        ],
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "lr_schedule": LR_SCHEDULE,
        "warmup_steps": WARMUP_STEPS,
        "context_length": CONTEXT_LENGTH,
        "training_dropout": 0.1,
        "rollout_evaluation_mode": "eval_dropout_disabled",
        "fixed_stopping_rule": (
            "Train every seed to 40000 updates and do not adapt the budget "
            "from results in this batch."
        ),
    }


def setup_identity(setup: Setup, dataset_family: str, output_root: Path) -> dict:
    return {
        "dataset_family": dataset_family,
        "topology": setup.topology,
        "environment": setup.env_name,
        "num_machines": setup.num_machines,
        "setup_cost_per_machine": setup.setup_cost_per_machine,
        "output_root": str(output_root),
    }


def family_tracking_path(output_base: Path, stem: str, dataset_family: str) -> Path:
    return output_base / f"{stem}_{dataset_family}.json"


def write_experiment_tracking(
    output_base: Path, dataset_family: str, provenance: dict
) -> None:
    specification = {
        "experiment": EXPERIMENT_NAME,
        "description": "DT gamma-v3 eight-setup fixed-budget batch",
        "dataset_family": dataset_family,
        "protocol": fixed_protocol(),
        "setups": [
            {
                "topology": setup.topology,
                "environment": setup.env_name,
                "num_machines": setup.num_machines,
                "setup_cost_per_machine": setup.setup_cost_per_machine,
                "relative_output_root": str(
                    setup.relative_output_root(dataset_family)
                ),
            }
            for setup in SETUPS
        ],
    }
    specification_path = family_tracking_path(
        output_base, "experiment_specification", dataset_family
    )
    freeze_json(specification_path, specification, "experiment specification")

    manifest_path = family_tracking_path(
        output_base, "experiment_manifest", dataset_family
    )
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
    else:
        manifest = {
            "experiment": EXPERIMENT_NAME,
            "dataset_family": dataset_family,
            "created_at": utc_now(),
            "experiment_specification": str(specification_path),
            "experiment_specification_sha256": sha256_file(specification_path),
            "invocations": [],
        }
    if manifest.get("dataset_family") != dataset_family:
        raise RuntimeError(
            f"Existing manifest has a different dataset family: {manifest_path}"
        )
    manifest["invocations"].append(provenance)
    manifest["last_updated_at"] = utc_now()
    write_json(manifest_path, manifest)


def freeze_setup_artifacts(
    output_root: Path,
    setup: Setup,
    dataset_family: str,
    config_path: Path,
    provenance: dict,
) -> tuple[Path, str]:
    config = load_json(config_path)
    frozen_config_path = output_root / "resolved_training_config.json"
    freeze_json(frozen_config_path, config, "resolved training config")
    config_sha256 = sha256_file(frozen_config_path)

    dataset_path = Path(str(config["dataset_path"]))
    metadata_source = dataset_path.parent / "dataset_metadata.json"
    metadata_snapshot = None
    metadata_sha256 = None
    if metadata_source.is_file():
        metadata_snapshot = output_root / "dataset_metadata_snapshot.json"
        freeze_json(
            metadata_snapshot,
            load_json(metadata_source),
            "dataset metadata snapshot",
        )
        metadata_sha256 = sha256_file(metadata_snapshot)

    setup_manifest = {
        "experiment": EXPERIMENT_NAME,
        "created_at": utc_now(),
        **setup_identity(setup, dataset_family, output_root),
        "source_generated_config": str(config_path),
        "resolved_training_config": str(frozen_config_path),
        "resolved_training_config_sha256": config_sha256,
        "dataset": {
            "path": str(dataset_path),
            "size_bytes": (
                dataset_path.stat().st_size if dataset_path.is_file() else None
            ),
            "metadata_source": (
                str(metadata_source) if metadata_source.is_file() else None
            ),
            "metadata_snapshot": str(metadata_snapshot) if metadata_snapshot else None,
            "metadata_snapshot_sha256": metadata_sha256,
        },
        "provenance_at_preparation": provenance,
    }
    existing_manifest = output_root / "run_manifest.json"
    if existing_manifest.is_file():
        setup_manifest["created_at"] = load_json(existing_manifest).get(
            "created_at", setup_manifest["created_at"]
        )
    setup_manifest["last_prepared_at"] = utc_now()
    write_json(existing_manifest, setup_manifest)

    write_json(
        output_root / "eight_setup_batch_protocol.json",
        {
            "experiment": "DT gamma-v3 eight-setup fixed-budget batch",
            **setup_identity(setup, dataset_family, output_root),
            **fixed_protocol(),
            "config_path": str(frozen_config_path),
            "config_sha256": config_sha256,
        },
    )
    return frozen_config_path, config_sha256


def write_seed_manifest(
    output_root: Path,
    setup: Setup,
    dataset_family: str,
    seed: int,
    status: str,
    frozen_config_path: Path,
    config_sha256: str,
    provenance: dict,
    error: str | None = None,
) -> None:
    run_dir = output_root / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "seed_run_manifest.json"
    if path.is_file():
        manifest = load_json(path)
    else:
        manifest = {
            "experiment": EXPERIMENT_NAME,
            "created_at": utc_now(),
            "events": [],
        }
    manifest.update(
        {
            **setup_identity(setup, dataset_family, output_root),
            "seed": seed,
            "resolved_training_config": str(frozen_config_path),
            "resolved_training_config_sha256": config_sha256,
        }
    )
    event = {
        "at": utc_now(),
        "status": status,
        "git_commit": provenance.get("git", {}).get("commit"),
    }
    if error:
        event["error"] = error
    manifest["events"].append(event)
    manifest["status"] = status
    manifest["last_updated_at"] = event["at"]
    if seed_is_complete(output_root, seed):
        selection = load_json(run_dir / "selected_checkpoint.json")
        manifest["selected_step"] = int(selection["selected_step"])
        manifest["final_evaluation"] = str(
            run_dir / f"selected_checkpoint_eval_{REEVAL_EPISODES}.json"
        )
    write_json(path, manifest)


def write_batch_progress(
    output_base: Path,
    dataset_family: str,
    active: tuple[str, int] | None = None,
    error: str | None = None,
) -> None:
    entries = []
    completed = 0
    for setup in SETUPS:
        output_root = output_base / setup.relative_output_root(dataset_family)
        for seed in SEEDS:
            complete = seed_is_complete(output_root, seed)
            if complete:
                status = "complete"
                completed += 1
            elif active == (setup.env_name, seed):
                status = "failed" if error else "running"
            elif (output_root / f"seed_{seed}").exists():
                status = "incomplete"
            else:
                status = "pending"
            entries.append(
                {
                    "environment": setup.env_name,
                    "num_machines": setup.num_machines,
                    "setup_cost_per_machine": setup.setup_cost_per_machine,
                    "seed": seed,
                    "status": status,
                    "run_dir": str(output_root / f"seed_{seed}"),
                    **({"error": error} if status == "failed" else {}),
                }
            )
    path = family_tracking_path(output_base, "batch_progress", dataset_family)
    created_at = load_json(path).get("created_at") if path.is_file() else utc_now()
    write_json(
        path,
        {
            "experiment": EXPERIMENT_NAME,
            "dataset_family": dataset_family,
            "created_at": created_at,
            "last_updated_at": utc_now(),
            "status": "complete" if completed == len(entries) else "running",
            "completed_seed_runs": completed,
            "total_seed_runs": len(entries),
            "entries": entries,
        },
    )


def refresh_seed_paths(output_root: Path, seed: int) -> None:
    """Repair absolute paths after an experiment family is relocated."""
    run_dir = output_root / f"seed_{seed}"
    selection_path = run_dir / "selected_checkpoint.json"
    if selection_path.is_file():
        selection = load_json(selection_path)
        selected_step = int(selection["selected_step"])
        selection["selected_checkpoint_dir"] = str(
            run_dir / "checkpoints" / f"step_{selected_step:07d}"
        )
        write_json(selection_path, selection)

    eval_path = run_dir / f"{seed}_eval.json"
    if eval_path.is_file():
        eval_rows = load_json(eval_path)
        changed = False
        for row in eval_rows:
            if row.get("checkpoint_dir") is not None:
                row["checkpoint_dir"] = str(
                    run_dir / "checkpoints" / f"step_{int(row['step']):07d}"
                )
                changed = True
        if changed:
            write_json(eval_path, eval_rows)

    best_path = run_dir / "best_checkpoint.json"
    if best_path.is_file():
        best = load_json(best_path)
        if best.get("best_checkpoint_dir") is not None:
            best["best_checkpoint_dir"] = str(run_dir / "checkpoints" / "best")
            write_json(best_path, best)


def relocate_family_results(
    source_base: Path,
    destination_base: Path,
    dataset_family: str,
    *,
    dry_run: bool = False,
    allowed_root: Path | None = None,
) -> int:
    """Move only one experiment family's eight result leaves into a shared base."""
    source_base = source_base.resolve()
    destination_base = destination_base.resolve()
    allowed_root = (allowed_root or REPO_ROOT / "Seed runs").resolve()
    if source_base == destination_base:
        raise ValueError("Relocation source and destination must be different.")
    for label, path in (("source", source_base), ("destination", destination_base)):
        try:
            path.relative_to(allowed_root)
        except ValueError as error:
            raise ValueError(
                f"Relocation {label} must stay inside {allowed_root}: {path}"
            ) from error

    moves: list[tuple[Path, Path]] = []
    conflicts = []
    for setup in SETUPS:
        relative = setup.relative_output_root(dataset_family)
        source = source_base / relative
        destination = destination_base / relative
        if source.exists() and destination.exists():
            conflicts.append((source, destination))
        elif source.is_dir():
            moves.append((source, destination))

    if conflicts:
        details = "\n".join(
            f"  source={source}\n  destination={destination}"
            for source, destination in conflicts
        )
        raise FileExistsError(
            "Refusing relocation because source and destination both exist:\n"
            f"{details}"
        )
    if not moves:
        destination_count = sum(
            (
                destination_base / setup.relative_output_root(dataset_family)
            ).is_dir()
            for setup in SETUPS
        )
        if destination_count == len(SETUPS):
            print("[RELOCATE] All eight setup results are already in place.", flush=True)
            return 0
        raise FileNotFoundError(
            f"No {dataset_family} setup results found under {source_base}"
        )

    for source, destination in moves:
        print(f"[RELOCATE] {source} -> {destination}", flush=True)
        if not dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
    return len(moves)


def aggregate_setup(output_root: Path, config_path: Path) -> None:
    aggregate_results(
        output_root=output_root,
        seeds=SEEDS,
        reeval_episodes=REEVAL_EPISODES,
        reeval_seed=REEVAL_SEED,
        config=load_json(config_path),
        selection_start_step=SELECTION_START_STEP,
        selection_end_step=SELECTION_END_STEP,
    )


def setup_summary_row(setup: Setup, dataset_family: str, output_root: Path) -> dict:
    summary = load_json(output_root / "summary_multiseed.json")
    return {
        "dataset_family": dataset_family,
        "topology": setup.topology,
        "environment": setup.env_name,
        "num_machines": setup.num_machines,
        "setup_cost_per_machine": setup.setup_cost_per_machine,
        "output_root": str(output_root),
        "discounted_cost_mean_across_seeds": summary[
            "discounted_cost_mean_across_seeds"
        ],
        "discounted_cost_std_across_seeds": summary[
            "discounted_cost_std_across_seeds"
        ],
        "discounted_return_mean_across_seeds": summary[
            "discounted_return_mean_across_seeds"
        ],
        "discounted_return_std_across_seeds": summary[
            "discounted_return_std_across_seeds"
        ],
        "per_seed": summary["per_seed"],
    }


def validate_matrix() -> None:
    if len(SETUPS) != 8:
        raise RuntimeError(f"Expected 8 setups, found {len(SETUPS)}")
    if len({setup.env_name for setup in SETUPS}) != len(SETUPS):
        raise RuntimeError("Environment names must be unique")
    missing = sorted(
        {
            setup.wrapper(family)
            for setup in SETUPS
            for family in ("plausible_mix", "threshold_only")
            if not (REPO_ROOT / "scripts" / setup.wrapper(family)).is_file()
        }
    )
    if missing:
        raise FileNotFoundError(f"Missing setup wrappers: {', '.join(missing)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one dataset family across all eight gamma-v3 DT environments. "
            "Setups and seeds are deliberately sequential."
        )
    )
    parser.add_argument(
        "--dataset-family",
        choices=("plausible_mix", "threshold_only"),
        default="plausible_mix",
        help="The eight plausible-mix setups are the default batch.",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        help="Defaults to 'Seed runs/new_runs' inside the repository.",
    )
    parser.add_argument(
        "--relocate-existing-output-base",
        type=Path,
        help=(
            "One-time migration: move this dataset family's setup result "
            "directories from the supplied base into --output-base before "
            "validation. Existing destinations are never overwritten."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tqdm", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_matrix()
    python = sys.executable
    output_base = (args.output_base or REPO_ROOT / "Seed runs" / "new_runs").resolve()
    batch_summary_path = output_base / f"summary_40k_{args.dataset_family}_8_setups.json"

    print(f"[REPO] {REPO_ROOT}", flush=True)
    print(f"[PYTHON] {python}", flush=True)
    print(f"[OUTPUT BASE] {output_base}", flush=True)
    print(
        f"[PLAN] 8 {args.dataset_family} setups x 3 seeds = 24 seed runs; "
        f"K={CONTEXT_LENGTH}; one setup and one seed at a time.",
        flush=True,
    )

    relocation_source = (
        args.relocate_existing_output_base.resolve()
        if args.relocate_existing_output_base
        else None
    )

    if args.dry_run:
        if relocation_source:
            relocate_family_results(
                relocation_source,
                output_base,
                args.dataset_family,
                dry_run=True,
            )
        for index, setup in enumerate(SETUPS, start=1):
            output_root = output_base / setup.relative_output_root(args.dataset_family)
            print(f"\n[DRY RUN {index:02d}/08] {output_root}", flush=True)
            config_path = prepare_config(
                setup, args.dataset_family, python, dry_run=True
            )
            for seed in SEEDS:
                print_command(
                    seed_pipeline_command(
                        config_path, output_root, seed, python, args.tqdm
                    )
                )
            if not args.skip_plots:
                print_command(plot_command(output_root, python))
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the fixed DT batch")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
    provenance = collect_provenance(torch)
    if relocation_source:
        moved = relocate_family_results(
            relocation_source, output_base, args.dataset_family
        )
        print(f"[RELOCATE] Moved {moved} setup result directories.", flush=True)
    write_experiment_tracking(output_base, args.dataset_family, provenance)
    write_batch_progress(output_base, args.dataset_family)

    completed_rows = []
    for index, setup in enumerate(SETUPS, start=1):
        output_root = output_base / setup.relative_output_root(args.dataset_family)
        print(f"\n[SETUP {index:02d}/08] {output_root}", flush=True)

        special_finalizer = (
            args.dataset_family == "plausible_mix"
            and setup.env_name == "gamma_v3_cs1000"
            and setup.num_machines == 40
        )
        if (
            special_finalizer
            and not setup_is_complete(output_root)
            and m40_cs1000_finalization_ready(output_root)
        ):
            print(
                "[CONTINUE] Detected the completed M40/Cs1000 diagnostic inputs; "
                "reusing seed 123 and continuing only seeds 234 and 345.",
                flush=True,
            )
            command = [
                python,
                str(REPO_ROOT / "scripts" / "run_dt_m40_cs1000_finalize_40k.py"),
                "--output-root",
                str(output_root),
            ]
            if args.tqdm:
                command.append("--tqdm")
            run(command, REPO_ROOT)

        generated_config_path = prepare_config(
            setup, args.dataset_family, python
        )
        config_path, config_sha256 = freeze_setup_artifacts(
            output_root,
            setup,
            args.dataset_family,
            generated_config_path,
            provenance,
        )

        for seed in SEEDS:
            if seed_is_complete(output_root, seed):
                refresh_seed_paths(output_root, seed)
                write_seed_manifest(
                    output_root,
                    setup,
                    args.dataset_family,
                    seed,
                    "complete_validated",
                    config_path,
                    config_sha256,
                    provenance,
                )
                print(f"[SKIP] seed {seed} is complete and validated", flush=True)
                continue
            run_dir = output_root / f"seed_{seed}"
            if run_dir.exists():
                print(
                    f"[RESTART] seed {seed} is incomplete; restarting its fixed "
                    "40k run in the same directory.",
                    flush=True,
                )
            write_seed_manifest(
                output_root,
                setup,
                args.dataset_family,
                seed,
                "running",
                config_path,
                config_sha256,
                provenance,
            )
            write_batch_progress(
                output_base, args.dataset_family, (setup.env_name, seed)
            )
            try:
                run(
                    seed_pipeline_command(
                        config_path, output_root, seed, python, args.tqdm
                    ),
                    REPO_ROOT,
                )
                if not seed_is_complete(output_root, seed):
                    raise RuntimeError(
                        f"Completion validation failed for seed {seed}: "
                        f"{output_root}"
                    )
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
                write_seed_manifest(
                    output_root,
                    setup,
                    args.dataset_family,
                    seed,
                    "failed",
                    config_path,
                    config_sha256,
                    provenance,
                    error=error,
                )
                write_batch_progress(
                    output_base,
                    args.dataset_family,
                    (setup.env_name, seed),
                    error=error,
                )
                raise
            write_seed_manifest(
                output_root,
                setup,
                args.dataset_family,
                seed,
                "complete",
                config_path,
                config_sha256,
                provenance,
            )
            write_batch_progress(output_base, args.dataset_family)
            print(f"[VALIDATED] seed {seed}", flush=True)

        aggregate_setup(output_root, config_path)
        if not args.skip_plots:
            run(plot_command(output_root, python), REPO_ROOT)
        completed_rows.append(
            setup_summary_row(setup, args.dataset_family, output_root)
        )
        write_json(
            batch_summary_path,
            {
                "status": "running" if index < len(SETUPS) else "complete",
                "updated_at": utc_now(),
                "dataset_family": args.dataset_family,
                "num_setups_expected": len(SETUPS),
                "num_setups_completed": len(completed_rows),
                "seeds": list(SEEDS),
                "setups": completed_rows,
            },
        )
        write_batch_progress(output_base, args.dataset_family)
        print(f"[SETUP COMPLETE] {index:02d}/08", flush=True)

    print(f"\n[DONE] {batch_summary_path}", flush=True)


if __name__ == "__main__":
    main()
