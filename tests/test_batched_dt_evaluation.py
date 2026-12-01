import sys
import unittest
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from maintenance_dt.environment import MachineMaintenanceEnv, observation_dim  # noqa: E402
from maintenance_dt.evaluation import (  # noqa: E402
    evaluate_dt_model_batched,
    sample_dt_action,
    sample_dt_actions_batch,
)
from maintenance_dt.model import DecisionTransformer  # noqa: E402


class BatchedActionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = DecisionTransformer(
            state_dim=3,
            action_dim=3,
            n_embd=16,
            n_head=2,
            n_block=1,
            block_size=4,
            dropout=0.0,
        )
        self.model.eval()

    def test_batch_matches_individual_get_action(self) -> None:
        state_histories = [
            [[0.0, 1.0, 2.0]],
            [[0.0, 0.0, 1.0], [1.0, 1.0, 2.0], [2.0, 2.0, 3.0]],
        ]
        action_histories = [
            [[0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ]
        rtg_histories = [[-1.0], [-3.0, -2.0, -1.0]]
        timestep_histories = [[0], [2, 3, 4]]

        batched = sample_dt_actions_batch(
            self.model,
            state_histories,
            action_histories,
            rtg_histories,
            timestep_histories,
            device="cpu",
        )
        individual = np.stack([
            sample_dt_action(
                self.model,
                states,
                actions,
                rtgs,
                timesteps,
                device="cpu",
            )
            for states, actions, rtgs, timesteps in zip(
                state_histories,
                action_histories,
                rtg_histories,
                timestep_histories,
            )
        ])
        np.testing.assert_array_equal(batched, individual)


class BatchedRolloutTest(unittest.TestCase):
    def test_batching_preserves_seeded_episode_results(self) -> None:
        env_name = "gamma_v3_cs100"
        num_machines = 3
        model = DecisionTransformer(
            state_dim=observation_dim(num_machines, env_name=env_name),
            action_dim=num_machines,
            n_embd=16,
            n_head=2,
            n_block=1,
            block_size=4,
            dropout=0.0,
        )
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        model.eval()

        def factory(seed: int):
            return MachineMaintenanceEnv(
                num_machines=num_machines,
                horizon=5,
                reward_is_negative_cost=True,
                seed=seed,
                env_name=env_name,
            )

        common = {
            "model": model,
            "env_factory": factory,
            "num_episodes": 4,
            "desired_return": -100.0,
            "eval_seed": 900,
            "state_scale": 9.0,
            "return_scale": 100.0,
            "discount": 0.95,
            "device": "cpu",
            "env_name": env_name,
        }
        sequential_batches = evaluate_dt_model_batched(
            eval_batch_size=1,
            eval_env_workers=1,
            **common,
        )
        one_batch = evaluate_dt_model_batched(
            eval_batch_size=4,
            eval_env_workers=2,
            **common,
        )
        for key in (
            "discounted_return",
            "discounted_return_std",
            "discounted_cost",
            "discounted_cost_std",
            "corrections",
            "raw_invalid_action_rate",
            "action_ones_per_step",
        ):
            self.assertAlmostEqual(sequential_batches[key], one_batch[key], places=10)


if __name__ == "__main__":
    unittest.main()
