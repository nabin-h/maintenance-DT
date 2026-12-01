"""Run the configured gamma-v3 benchmark for one method."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from run_dt_gamma_v3_eight_setup_batch import SETUPS, prepare_config, seed_pipeline_command

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("dt", "iql", "td3bc", "bppo"))
    parser.add_argument(
        "--dataset-family", choices=("both", "plausible_mix", "threshold_only"),
        default="both",
    )
    parser.add_argument("--environment", choices=[setup.env_name for setup in SETUPS])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Print configured launches.")
    args = parser.parse_args()
    if (args.environment is None) != (args.seed is None):
        parser.error("--environment and --seed must be specified together")
    setup = next((setup for setup in SETUPS if setup.env_name == args.environment), None)
    if setup and args.dataset_family == "both":
        parser.error("select one dataset family for a single run")

    config_path = ROOT / "configs" / args.method / "benchmark.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    workdir = ROOT if args.method == "dt" else ROOT / "baselines" / args.method
    base_command = [sys.executable, str(workdir / config["script"]), *config["args"]]

    if args.method == "dt" and setup:
        config_path = prepare_config(setup, args.dataset_family, sys.executable, args.dry_run)
        output = ROOT / "outputs" / "dt-single" / setup.relative_output_root(args.dataset_family)
        commands = [
            seed_pipeline_command(
                config_path, output, args.seed, sys.executable, "--tqdm" in config["args"]
            )
        ]
    elif args.method == "dt":
        families = (
            ("plausible_mix", "threshold_only")
            if args.dataset_family == "both"
            else (args.dataset_family,)
        )
        commands = [base_command + ["--dataset-family", family] for family in families]
    else:
        modes = {"both": "plausible,threshold", "plausible_mix": "plausible", "threshold_only": "threshold"}
        commands = [base_command + ["--dt_repo", str(ROOT), "--modes", modes[args.dataset_family]]]
        if setup:
            commands[0].extend([
                "--machine_types", setup.topology,
                "--num_machines", str(setup.num_machines),
                "--setup_cost_per_machine", str(setup.setup_cost_per_machine),
                "--seeds", str(args.seed),
            ])

    for command in commands:
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=workdir, check=True)


if __name__ == "__main__":
    main()
