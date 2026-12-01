from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class MLPBCModel(nn.Module):
    """Gym-style percentile-BC MLP over a fixed window of past states."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_len: int = 1,
        hidden_dim: int = 256,
        n_layer: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_layer < 1:
            raise ValueError("n_layer must be positive.")
        if context_len < 1:
            raise ValueError("context_len must be positive.")

        layers: list[nn.Module] = [nn.Linear(context_len * state_dim, hidden_dim)]
        for _ in range(n_layer - 1):
            layers.extend(
                [
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                ]
            )
        layers.extend(
            [
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, action_dim),
            ]
        )
        self.model = nn.Sequential(*layers)
        self.state_dim = int(state_dim)
        self.act_dim = int(action_dim)
        self.context_len = int(context_len)
        self.max_length = self.context_len

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if states.ndim != 3:
            raise ValueError("states must have shape (batch, context_len, state_dim).")
        if states.shape[1:] != (self.context_len, self.state_dim):
            raise ValueError(
                "states must match the configured context_len and state_dim."
            )
        return self.model(states.reshape(states.shape[0], -1))


def trajectory_return(trajectory: dict) -> float:
    """Return the episode score used to rank trajectories for percentile BC."""
    rtg = trajectory.get("rtg")
    if rtg is not None and len(rtg) > 0:
        return float(rtg[0])
    rewards = trajectory.get("rewards")
    if rewards is None:
        raise ValueError("Each trajectory must contain rtg or rewards.")
    return float(np.sum(np.asarray(rewards, dtype=np.float64)))


def select_top_percentile_trajectories(
    trajectories: Sequence[dict],
    percentile: float,
) -> tuple[list[dict], dict[str, float | int]]:
    """Select the best trajectories up to the requested timestep fraction."""
    if not trajectories:
        raise ValueError("Cannot select from an empty trajectory dataset.")
    if not 0.0 < percentile <= 100.0:
        raise ValueError("percentile must be in (0, 100].")

    lengths = np.asarray([len(traj["states"]) for traj in trajectories], dtype=np.int64)
    if np.any(lengths <= 0):
        raise ValueError("All trajectories must contain at least one timestep.")
    returns = np.asarray([trajectory_return(traj) for traj in trajectories], dtype=np.float64)
    target_timesteps = max(int((percentile / 100.0) * int(lengths.sum())), 1)
    sorted_indices = np.argsort(returns, kind="stable")

    selected_indices = [int(sorted_indices[-1])]
    selected_timesteps = int(lengths[selected_indices[0]])
    for position in range(len(sorted_indices) - 2, -1, -1):
        index = int(sorted_indices[position])
        trajectory_length = int(lengths[index])
        if selected_timesteps + trajectory_length > target_timesteps:
            break
        selected_indices.append(index)
        selected_timesteps += trajectory_length

    selected = [trajectories[index] for index in selected_indices]
    selected_returns = returns[selected_indices]
    metadata: dict[str, float | int] = {
        "percentile": float(percentile),
        "total_trajectories": int(len(trajectories)),
        "selected_trajectories": int(len(selected)),
        "total_timesteps": int(lengths.sum()),
        "target_timesteps": int(target_timesteps),
        "selected_timesteps": int(selected_timesteps),
        "selected_timestep_fraction": float(selected_timesteps / lengths.sum()),
        "return_cutoff": float(np.min(selected_returns)),
        "selected_return_mean": float(np.mean(selected_returns)),
        "selected_return_max": float(np.max(selected_returns)),
    }
    return selected, metadata


def trajectory_sampling_probabilities(trajectories: Sequence[dict]) -> np.ndarray:
    lengths = np.asarray([len(traj["states"]) for traj in trajectories], dtype=np.float64)
    return lengths / lengths.sum()


def compute_state_statistics(
    trajectories: Sequence[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute full-dataset state statistics without concatenating all trajectories."""
    if not trajectories:
        raise ValueError("Cannot compute state statistics from an empty dataset.")

    state_sum = None
    state_square_sum = None
    count = 0
    for trajectory in trajectories:
        states = np.asarray(trajectory["states"], dtype=np.float64)
        if states.ndim != 2 or states.shape[0] == 0:
            raise ValueError("Trajectory states must be a non-empty two-dimensional array.")
        if state_sum is None:
            state_sum = np.zeros(states.shape[1], dtype=np.float64)
            state_square_sum = np.zeros(states.shape[1], dtype=np.float64)
        state_sum += states.sum(axis=0)
        state_square_sum += np.square(states).sum(axis=0)
        count += states.shape[0]

    state_mean = state_sum / count
    state_variance = np.maximum(state_square_sum / count - np.square(state_mean), 0.0)
    state_std = np.sqrt(state_variance) + 1e-6
    return state_mean.astype(np.float32), state_std.astype(np.float32)


def sample_bc_batch(
    trajectories: Sequence[dict],
    probabilities: np.ndarray,
    batch_size: int,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    context_len: int,
    rng: np.random.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    trajectory_indices = rng.choice(
        len(trajectories), size=batch_size, replace=True, p=probabilities
    )
    state_contexts = []
    actions = []
    for trajectory_index in trajectory_indices:
        trajectory = trajectories[int(trajectory_index)]
        trajectory_states = np.asarray(trajectory["states"], dtype=np.float32)
        trajectory_actions = np.asarray(trajectory["actions"], dtype=np.float32)
        start = int(rng.integers(len(trajectory_states)))
        state_sequence = trajectory_states[start : start + context_len]
        target_index = start + len(state_sequence) - 1
        state_contexts.append(
            build_state_context(state_sequence, context_len, state_mean, state_std)
        )
        actions.append(trajectory_actions[target_index])

    state_tensor = torch.as_tensor(
        np.stack(state_contexts),
        dtype=torch.float32,
        device=device,
    )
    action_tensor = torch.as_tensor(
        np.stack(actions), dtype=torch.float32, device=device
    )
    return state_tensor, action_tensor


def build_state_context(
    states: np.ndarray,
    context_len: int,
    state_mean: np.ndarray,
    state_std: np.ndarray,
) -> np.ndarray:
    """Left-pad and normalize a state window as in the official Gym BC setup."""
    state_array = np.asarray(states, dtype=np.float32)
    if state_array.ndim != 2 or state_array.shape[0] == 0:
        raise ValueError("states must be a non-empty two-dimensional array.")
    state_array = state_array[-context_len:]
    context = np.zeros((context_len, state_array.shape[1]), dtype=np.float32)
    context[-len(state_array) :] = state_array
    return (context - state_mean) / state_std
