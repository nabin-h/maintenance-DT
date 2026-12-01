import json
import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)


def _build_mlp(input_dim: int,
               hidden_dims: Sequence[int],
               output_dim: int,
               final_activation=None) -> nn.Sequential:
    layers = []
    prev_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(nn.ReLU())
        prev_dim = hidden_dim
    layers.append(nn.Linear(prev_dim, output_dim))
    if final_activation is not None:
        layers.append(final_activation())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 hidden_dims: Sequence[int],
                 action_representation: str = "zero_one"):
        super().__init__()
        self.net = _build_mlp(obs_dim, hidden_dims, action_dim)
        self.action_representation = action_representation

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        logits = self.net(observations)
        if self.action_representation == "signed":
            return torch.tanh(logits)
        return torch.sigmoid(logits)


class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        self.net = _build_mlp(obs_dim + action_dim, hidden_dims, 1)

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([observations, actions], dim=-1))


@dataclass
class TD3BCConfig:
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    discount: float = 0.95
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_freq: int = 2
    alpha: float = 2.5
    hidden_dims: Sequence[int] = (256, 256)
    device: str = "cpu"
    action_representation: str = "zero_one"
    state_mean: Optional[np.ndarray] = None
    state_std: Optional[np.ndarray] = None


class TD3BCAgent:
    def __init__(self,
                 seed: int,
                 observations: np.ndarray,
                 actions: np.ndarray,
                 config: TD3BCConfig):
        _seed_everything(seed)

        self.device = torch.device(config.device)
        self.discount = config.discount
        self.tau = config.tau
        self.policy_noise = config.policy_noise
        self.noise_clip = config.noise_clip
        self.policy_freq = config.policy_freq
        self.alpha = config.alpha
        self.total_it = 0
        if config.action_representation not in {"zero_one", "signed"}:
            raise ValueError(
                "action_representation must be either 'zero_one' or 'signed'")
        self.action_representation = config.action_representation

        obs_dim = int(np.prod(observations.shape[1:]))
        action_dim = int(np.prod(actions.shape[1:]))
        hidden_dims = tuple(config.hidden_dims)
        self.obs_dim = obs_dim
        self.state_mean: Optional[torch.Tensor] = None
        self.state_std: Optional[torch.Tensor] = None
        if config.state_mean is not None or config.state_std is not None:
            if config.state_mean is None or config.state_std is None:
                raise ValueError("state_mean and state_std must be provided together")
            self.set_state_normalization(config.state_mean, config.state_std)

        self.actor = Actor(
            obs_dim, action_dim, hidden_dims, self.action_representation).to(self.device)
        self.actor_target = Actor(
            obs_dim, action_dim, hidden_dims, self.action_representation).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic1 = Critic(obs_dim, action_dim, hidden_dims).to(self.device)
        self.critic2 = Critic(obs_dim, action_dim, hidden_dims).to(self.device)
        self.critic1_target = Critic(obs_dim, action_dim, hidden_dims).to(self.device)
        self.critic2_target = Critic(obs_dim, action_dim, hidden_dims).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.critic_lr)

    def set_state_normalization(self,
                                state_mean: np.ndarray,
                                state_std: np.ndarray) -> None:
        mean = np.asarray(state_mean, dtype=np.float32).reshape(-1)
        std = np.asarray(state_std, dtype=np.float32).reshape(-1)
        if mean.shape != (self.obs_dim,) or std.shape != (self.obs_dim,):
            raise ValueError(
                f"State normalization shape mismatch: expected {(self.obs_dim,)}, "
                f"got mean={mean.shape}, std={std.shape}")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
            raise ValueError("State normalization statistics must be finite")
        if np.any(std <= 0.0):
            raise ValueError("State normalization standard deviations must be positive")
        self.state_mean = torch.as_tensor(mean, device=self.device).reshape(1, -1)
        self.state_std = torch.as_tensor(std, device=self.device).reshape(1, -1)

    def normalize_observations(self, observations: torch.Tensor) -> torch.Tensor:
        if self.state_mean is None or self.state_std is None:
            return observations
        return (observations - self.state_mean) / self.state_std

    def set_action_representation(self, action_representation: str) -> None:
        if action_representation not in {"zero_one", "signed"}:
            raise ValueError(
                "action_representation must be either 'zero_one' or 'signed'")
        self.action_representation = action_representation
        self.actor.action_representation = action_representation
        self.actor_target.action_representation = action_representation

    def dataset_actions_to_internal(self, actions: torch.Tensor) -> torch.Tensor:
        if self.action_representation == "signed":
            return 2.0 * actions - 1.0
        return actions

    def actor_outputs_to_zero_one(self, actions: torch.Tensor) -> torch.Tensor:
        if self.action_representation == "signed":
            return 0.5 * (actions + 1.0)
        return actions

    def load_checkpoint_metadata(self, checkpoint_dir: str) -> bool:
        metadata_path = os.path.join(checkpoint_dir, "td3bc_metadata.json")
        if not os.path.isfile(metadata_path):
            return False
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        self.set_action_representation(
            str(metadata.get("action_representation", "zero_one")))
        return True

    def load_state_normalization(self, checkpoint_dir: str) -> bool:
        normalization_path = os.path.join(checkpoint_dir, "state_normalization.npz")
        if not os.path.isfile(normalization_path):
            return False
        with np.load(normalization_path) as payload:
            self.set_state_normalization(payload["mean"], payload["std"])
        return True

    def sample_actions(self, observation: np.ndarray, temperature: float = 0.0) -> np.ndarray:
        del temperature
        observation_t = torch.as_tensor(
            np.asarray(observation, dtype=np.float32),
            device=self.device).reshape(1, -1)
        observation_t = self.normalize_observations(observation_t)
        with torch.no_grad():
            action = self.actor_outputs_to_zero_one(self.actor(observation_t))
        action_np = action.cpu().numpy()[0]
        return (action_np >= 0.5).astype(np.int32)

    def update(self, batch) -> Dict[str, float]:
        self.total_it += 1

        obs = torch.as_tensor(batch.observations, device=self.device, dtype=torch.float32)
        actions = torch.as_tensor(batch.actions, device=self.device, dtype=torch.float32)
        actions = self.dataset_actions_to_internal(actions)
        rewards = torch.as_tensor(batch.rewards, device=self.device, dtype=torch.float32).unsqueeze(-1)
        masks = torch.as_tensor(batch.masks, device=self.device, dtype=torch.float32).unsqueeze(-1)
        next_obs = torch.as_tensor(batch.next_observations, device=self.device, dtype=torch.float32)
        obs = self.normalize_observations(obs)
        next_obs = self.normalize_observations(next_obs)

        with torch.no_grad():
            noise = torch.randn_like(actions) * self.policy_noise
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            next_actions = self.actor_target(next_obs) + noise
            if self.action_representation == "signed":
                next_actions = next_actions.clamp(-1.0, 1.0)
            else:
                next_actions = next_actions.clamp(0.0, 1.0)

            target_q1 = self.critic1_target(next_obs, next_actions)
            target_q2 = self.critic2_target(next_obs, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards + masks * self.discount * target_q

        current_q1 = self.critic1(obs, actions)
        current_q2 = self.critic2(obs, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        info: Dict[str, float] = {
            "critic_loss": float(critic_loss.detach().cpu().item()),
            "q1_mean": float(current_q1.detach().mean().cpu().item()),
            "q2_mean": float(current_q2.detach().mean().cpu().item()),
            "target_q_mean": float(target_q.detach().mean().cpu().item()),
        }

        if self.total_it % self.policy_freq == 0:
            pi = self.actor(obs)
            q_pi = self.critic1(obs, pi)
            lambda_coef = self.alpha / q_pi.abs().mean().detach().clamp(min=1e-6)
            # TD3+BC uses an L2 cloning penalty because the actor is a deterministic
            # continuous policy over a relaxed [0, 1]^M action space.
            bc_loss = F.mse_loss(pi, actions)
            actor_loss = -lambda_coef * q_pi.mean() + bc_loss

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            _soft_update(self.actor_target, self.actor, self.tau)
            _soft_update(self.critic1_target, self.critic1, self.tau)
            _soft_update(self.critic2_target, self.critic2, self.tau)

            info.update({
                "actor_loss": float(actor_loss.detach().cpu().item()),
                "bc_loss": float(bc_loss.detach().cpu().item()),
                "lambda_coef": float(lambda_coef.detach().cpu().item()),
            })

        return info

    def save(self, checkpoint_dir: str) -> None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.save(self.actor.state_dict(), os.path.join(checkpoint_dir, "actor.pt"))
        torch.save(self.actor_target.state_dict(), os.path.join(checkpoint_dir, "actor_target.pt"))
        torch.save(self.critic1.state_dict(), os.path.join(checkpoint_dir, "critic1.pt"))
        torch.save(self.critic2.state_dict(), os.path.join(checkpoint_dir, "critic2.pt"))
        torch.save(self.critic1_target.state_dict(), os.path.join(checkpoint_dir, "critic1_target.pt"))
        torch.save(self.critic2_target.state_dict(), os.path.join(checkpoint_dir, "critic2_target.pt"))
        torch.save(self.actor_optimizer.state_dict(), os.path.join(checkpoint_dir, "actor_optim.pt"))
        torch.save(self.critic_optimizer.state_dict(), os.path.join(checkpoint_dir, "critic_optim.pt"))
        torch.save({"total_it": self.total_it}, os.path.join(checkpoint_dir, "training_state.pt"))
        with open(os.path.join(checkpoint_dir, "td3bc_metadata.json"),
                  "w", encoding="utf-8") as handle:
            json.dump({
                "action_representation": self.action_representation,
            }, handle, indent=2)
        if self.state_mean is not None and self.state_std is not None:
            np.savez(
                os.path.join(checkpoint_dir, "state_normalization.npz"),
                mean=self.state_mean.detach().cpu().numpy().reshape(-1),
                std=self.state_std.detach().cpu().numpy().reshape(-1),
            )

    def load(self, checkpoint_dir: str) -> None:
        self.load_checkpoint_metadata(checkpoint_dir)
        self.actor.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "actor.pt"), map_location=self.device))
        self.actor_target.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "actor_target.pt"), map_location=self.device))
        self.critic1.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "critic1.pt"), map_location=self.device))
        self.critic2.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "critic2.pt"), map_location=self.device))
        self.critic1_target.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "critic1_target.pt"), map_location=self.device))
        self.critic2_target.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "critic2_target.pt"), map_location=self.device))
        self.actor_optimizer.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "actor_optim.pt"), map_location=self.device))
        self.critic_optimizer.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "critic_optim.pt"), map_location=self.device))
        training_state = torch.load(
            os.path.join(checkpoint_dir, "training_state.pt"), map_location=self.device)
        self.total_it = int(training_state.get("total_it", 0))
        self.load_state_normalization(checkpoint_dir)
