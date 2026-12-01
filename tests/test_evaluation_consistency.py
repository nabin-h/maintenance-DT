from __future__ import annotations

import unittest

import numpy as np

from maintenance_dt.environment import MachineMaintenanceEnv, threshold_policy
from maintenance_dt.evaluation import _summarize_stats, evaluate_policy_fn, reference_action_for_state


class EvaluationConsistencyTests(unittest.TestCase):
    def test_short_metric_names_are_discounted(self) -> None:
        summary = _summarize_stats(
            {
                "return": [-100.0, -120.0],
                "cost": [100.0, 120.0],
                "discounted_return": [-80.0, -90.0],
                "discounted_cost": [80.0, 90.0],
            }
        )
        self.assertEqual(summary["return"], summary["discounted_return"])
        self.assertEqual(summary["cost"], summary["discounted_cost"])
        self.assertEqual(summary["undiscounted_return"], -110.0)
        self.assertEqual(summary["undiscounted_cost"], 110.0)

    def test_generated_threshold_policy_matches_direct_rule(self) -> None:
        env_name = "gamma_v3_cs50"
        reference_policy = {
            "policy_type": "component_threshold",
            "threshold": 7,
        }
        direct_env = MachineMaintenanceEnv(
            num_machines=10,
            horizon=20,
            seed=123,
            env_name=env_name,
        )
        reference_env = MachineMaintenanceEnv(
            num_machines=10,
            horizon=20,
            seed=123,
            env_name=env_name,
        )

        direct = evaluate_policy_fn(
            lambda observation: threshold_policy(
                observation, threshold=7, env_name=env_name
            ),
            direct_env,
            num_episodes=10,
            env_name=env_name,
        )
        generated = evaluate_policy_fn(
            lambda observation: reference_action_for_state(
                reference_policy,
                tuple(np.asarray(observation, dtype=np.int32).tolist()),
                10,
            ),
            reference_env,
            num_episodes=10,
            env_name=env_name,
        )

        self.assertEqual(direct["discounted_cost"], generated["discounted_cost"])
        self.assertEqual(direct["undiscounted_cost"], generated["undiscounted_cost"])


if __name__ == "__main__":
    unittest.main()
