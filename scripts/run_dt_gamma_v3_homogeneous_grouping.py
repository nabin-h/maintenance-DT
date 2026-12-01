from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts import run_dt_gamma_v3_plausible as pipeline  # noqa: E402


ENVIRONMENTS = {
    5: {
        5: ("gamma_v3_cs25", 25.0),
        10: ("gamma_v3_cs50", 50.0),
        20: ("gamma_v3_cs100", 100.0),
        40: ("gamma_v3_cs200", 200.0),
    },
    25: {
        5: ("gamma_v3_cs125", 125.0),
        10: ("gamma_v3_cs250", 250.0),
        20: ("gamma_v3_cs500", 500.0),
        40: ("gamma_v3_cs1000", 1000.0),
    },
}


def requested_settings() -> tuple[int, int]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--num_machines", type=int, default=20)
    parser.add_argument(
        "--setup_cost_per_machine", type=int, choices=sorted(ENVIRONMENTS), default=25
    )
    args, _ = parser.parse_known_args()
    return int(args.num_machines), int(args.setup_cost_per_machine)


def remove_wrapper_arguments() -> None:
    forwarded = [sys.argv[0]]
    skip_next = False
    for argument in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if argument == "--setup_cost_per_machine":
            skip_next = True
            continue
        if argument.startswith("--setup_cost_per_machine="):
            continue
        forwarded.append(argument)
    sys.argv = forwarded


def main() -> None:
    num_machines, setup_cost_per_machine = requested_settings()
    if num_machines not in ENVIRONMENTS[setup_cost_per_machine]:
        raise ValueError("The homogeneous gamma-v3 study supports M5, M10, M20, and M40.")
    env_name, setup_cost = ENVIRONMENTS[setup_cost_per_machine][num_machines]
    pipeline.ENV_NAME = env_name
    pipeline.EXPECTED_SETUP_COST = setup_cost
    pipeline.EXPECTED_NUM_MACHINES = num_machines
    pipeline.SINGLE_MACHINE_SETUP_COST = float(setup_cost_per_machine)
    pipeline.SINGLE_MACHINE_OPTIMAL_THRESHOLD = 6
    pipeline.SOURCES = ("t7", "t8", "t7_o5", "t8_o5", "t8_o6")
    pipeline.REFERENCE_SOURCES = ("t9_o4",)
    remove_wrapper_arguments()
    pipeline.main()


if __name__ == "__main__":
    main()
