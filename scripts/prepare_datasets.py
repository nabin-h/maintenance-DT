"""Generate shared gamma-v3 datasets for DT and the baselines."""

import argparse
import subprocess
import sys

from run_dt_gamma_v3_eight_setup_batch import REPO_ROOT, SETUPS, prepare_command
from run_dt_gamma_v3_small_setup_batch import SMALL_SETUPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", choices=("benchmark", "small"), default="benchmark")
    parser.add_argument(
        "--dataset-family",
        choices=("both", "plausible_mix", "threshold_only"),
        default="both",
    )
    parser.add_argument("--environment", help="Generate datasets for just this environment.")
    args = parser.parse_args()

    setups = SETUPS if args.matrix == "benchmark" else SMALL_SETUPS
    if args.environment:
        setups = tuple(setup for setup in setups if setup.env_name == args.environment)
        if not setups:
            parser.error(f"{args.environment!r} is absent from the {args.matrix} matrix")
    families = (
        ("plausible_mix", "threshold_only")
        if args.dataset_family == "both"
        else (args.dataset_family,)
    )
    for setup in setups:
        for family in families:
            command = prepare_command(setup, family, sys.executable)
            subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
