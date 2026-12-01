from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts import run_dt_gamma_v3_eight_setup_batch as batch  # noqa: E402


SMALL_SETUPS = (
    batch.Setup("homogeneous", 5, 5, "gamma_v3_cs25"),
    batch.Setup("homogeneous", 5, 25, "gamma_v3_cs125"),
    batch.Setup("homogeneous", 10, 5, "gamma_v3_cs50"),
    batch.Setup("homogeneous", 10, 25, "gamma_v3_cs250"),
    batch.Setup("heterogeneous", 5, 5, "gamma_v3_hetero_cs5n_m5"),
    batch.Setup("heterogeneous", 5, 25, "gamma_v3_hetero_cs25n_m5"),
    batch.Setup("heterogeneous", 10, 5, "gamma_v3_hetero_cs5n_m10"),
    batch.Setup("heterogeneous", 10, 25, "gamma_v3_hetero_cs25n_m10"),
)


def has_output_base_argument(arguments: list[str]) -> bool:
    return any(
        argument == "--output-base" or argument.startswith("--output-base=")
        for argument in arguments
    )


def main() -> None:
    batch.SETUPS = SMALL_SETUPS
    batch.EXPERIMENT_NAME = "dt_gamma_v3_small_40k_lr1e4_k64"
    if not has_output_base_argument(sys.argv[1:]):
        sys.argv.extend(
            [
                "--output-base",
                str(REPO_ROOT / "Seed runs" / "small_40k_lr1e4_k64"),
            ]
        )
    batch.main()


if __name__ == "__main__":
    main()
