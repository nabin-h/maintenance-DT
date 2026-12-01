from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from maintenance_dt.environment import get_env_spec
from maintenance_dt.dataset import compute_prompt_statistics
from scripts import run_dt_gamma_v3_heterogeneous_grouping
from scripts import run_dt_gamma_v3_heterogeneous_threshold_only
from scripts import run_dt_gamma_v3_homogeneous_grouping
from scripts import run_dt_gamma_v3_homogeneous_threshold_only


EXPECTED = {
    ("homogeneous", 5, 5): ("gamma_v3_cs25", 25.0),
    ("homogeneous", 5, 10): ("gamma_v3_cs50", 50.0),
    ("homogeneous", 25, 5): ("gamma_v3_cs125", 125.0),
    ("homogeneous", 25, 10): ("gamma_v3_cs250", 250.0),
    ("heterogeneous", 5, 5): ("gamma_v3_hetero_cs5n_m5", 25.0),
    ("heterogeneous", 5, 10): ("gamma_v3_hetero_cs5n_m10", 50.0),
    ("heterogeneous", 25, 5): ("gamma_v3_hetero_cs25n_m5", 125.0),
    ("heterogeneous", 25, 10): ("gamma_v3_hetero_cs25n_m10", 250.0),
}


class GammaV3SmallSystemTests(unittest.TestCase):
    def test_prompt_statistics_do_not_require_torch(self) -> None:
        statistics = compute_prompt_statistics([{"rtg": [1.0]}, {"rtg": [3.0]}])
        self.assertEqual(statistics["min"], 1.0)
        self.assertEqual(statistics["max"], 3.0)

    def test_setup_costs_and_component_classes(self) -> None:
        for (machine_type, _, machines), (env_name, setup_cost) in EXPECTED.items():
            spec = get_env_spec(env_name)
            self.assertEqual(spec["cs"], setup_cost)
            if machine_type == "heterogeneous":
                self.assertEqual(spec["expected_num_machines"], machines)
                self.assertEqual(len(spec["component_classes"]), machines)
        self.assertEqual(
            get_env_spec("gamma_v3_hetero_cs5n_m5")["component_classes"],
            ("slow", "slow", "medium", "medium", "fast"),
        )
        self.assertEqual(
            get_env_spec("gamma_v3_hetero_cs5n_m10")["component_classes"],
            ("slow",) * 4 + ("medium",) * 3 + ("fast",) * 3,
        )

    def test_dataset_wrappers_select_small_environments(self) -> None:
        wrappers = {
            ("homogeneous", "plausible"): run_dt_gamma_v3_homogeneous_grouping,
            ("homogeneous", "threshold"): run_dt_gamma_v3_homogeneous_threshold_only,
            ("heterogeneous", "plausible"): run_dt_gamma_v3_heterogeneous_grouping,
            ("heterogeneous", "threshold"): run_dt_gamma_v3_heterogeneous_threshold_only,
        }
        for (machine_type, setup_cost, machines), (env_name, total_cost) in EXPECTED.items():
            for mode in ("plausible", "threshold"):
                wrapper = wrappers[(machine_type, mode)]
                module = wrapper.pipeline
                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "runner",
                            "--num_machines", str(machines),
                            "--setup_cost_per_machine", str(setup_cost),
                        ],
                    ),
                    patch.object(module, "main") as pipeline_main,
                ):
                    wrapper.main()
                    self.assertEqual(module.ENV_NAME, env_name)
                    self.assertEqual(module.EXPECTED_SETUP_COST, total_cost)
                    self.assertEqual(module.EXPECTED_NUM_MACHINES, machines)
                    self.assertEqual(module.SINGLE_MACHINE_SETUP_COST, float(setup_cost))
                    pipeline_main.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
