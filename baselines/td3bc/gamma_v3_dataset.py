import pickle
from typing import List

import numpy as np

from dataset_utils import Dataset


def _as_float32_array(items: List[np.ndarray]) -> np.ndarray:
    return np.asarray(items, dtype=np.float32)


class CustomTrajectoryDataset(Dataset):
    def __init__(self,
                 trajectory_path: str,
                 reward_is_negative_cost: bool = True):
        with open(trajectory_path, "rb") as f:
            trajectories = pickle.load(f)

        observations = []
        actions = []
        rewards = []
        masks = []
        dones_float = []
        next_observations = []

        for traj in trajectories:
            states = traj["states"]
            traj_actions = traj["actions"]
            traj_rewards = traj["rewards"]
            reward_definition = str(
                traj.get("reward_definition", "")
            ).strip().lower()

            traj_len = len(states)
            if traj_len == 0:
                continue

            for t in range(traj_len):
                obs = np.asarray(states[t], dtype=np.float32)
                action = np.asarray(traj_actions[t], dtype=np.float32)
                reward = float(traj_rewards[t])
                # New DT datasets already store reward = -cost. Preserve the
                # legacy conversion only for older, unmarked cost datasets.
                if reward_is_negative_cost and reward_definition not in {
                    "negative_cost",
                    "reward = -cost",
                }:
                    reward = -reward

                reward = reward / 100.0 # Scale rewards (controls critic loss)

                if t + 1 < traj_len:
                    next_obs = np.asarray(states[t + 1], dtype=np.float32)
                    done = 0.0
                    mask = 1.0
                else:
                    # The saved dataset truncates at the stored horizon, so we
                    # mark the final transition as terminal for offline training.
                    next_obs = obs.copy()
                    done = 1.0
                    mask = 0.0

                observations.append(obs)
                actions.append(action)
                rewards.append(reward)
                masks.append(mask)
                dones_float.append(done)
                next_observations.append(next_obs)

        observations = _as_float32_array(observations)
        actions = _as_float32_array(actions)
        rewards = np.asarray(rewards, dtype=np.float32)
        masks = np.asarray(masks, dtype=np.float32)
        dones_float = np.asarray(dones_float, dtype=np.float32)
        next_observations = _as_float32_array(next_observations)

        super().__init__(observations=observations,
                         actions=actions,
                         rewards=rewards,
                         masks=masks,
                         dones_float=dones_float,
                         next_observations=next_observations,
                         size=len(observations))
