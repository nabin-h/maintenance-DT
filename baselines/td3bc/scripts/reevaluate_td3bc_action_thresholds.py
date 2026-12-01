"""Reevaluate saved gamma-v3 TD3+BC checkpoints at multiple action thresholds.

This script does not retrain the policy.  It decodes the same continuous actor
outputs at each requested threshold, applies the benchmark's normal feasibility
projection, and evaluates every threshold on identical seeded episodes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def parse_thresholds(raw: str) -> list[float]:
    thresholds = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if not thresholds:
        raise argparse.ArgumentTypeError("at least one threshold is required")
    if any(value < 0.0 or value > 1.0 for value in thresholds):
        raise argparse.ArgumentTypeError("thresholds must be in [0, 1]")
    return thresholds


def load_modules(repo_root: Path) -> dict[str, Any]:
    if not repo_root.is_dir():
        raise FileNotFoundError(f"TD3+BC repository not found: {repo_root}")
    sys.path.insert(0, str(repo_root))

    import gamma_v3_custom_env

    sys.modules["custom_env"] = gamma_v3_custom_env
    import gamma_v3_evaluation

    sys.modules["evaluation"] = gamma_v3_evaluation
    from td3bc_machine import TD3BCAgent, TD3BCConfig

    return {
        "env_module": gamma_v3_custom_env,
        "evaluation_module": gamma_v3_evaluation,
        "agent_class": TD3BCAgent,
        "config_class": TD3BCConfig,
    }


class ThresholdedAgent:
    """Decode a loaded continuous TD3+BC actor at a chosen threshold."""

    def __init__(self, agent: Any, threshold: float):
        self.agent = agent
        self.threshold = float(threshold)
        self._continuous_actions: list[np.ndarray] = []

    def sample_actions(self, observation: np.ndarray, temperature: float = 0.0) -> np.ndarray:
        del temperature
        observation_t = torch.as_tensor(
            np.asarray(observation, dtype=np.float32),
            device=self.agent.device,
        ).reshape(1, -1)
        observation_t = self.agent.normalize_observations(observation_t)
        with torch.no_grad():
            continuous_action = self.agent.actor_outputs_to_zero_one(
                self.agent.actor(observation_t)
            ).cpu().numpy()[0]
        self._continuous_actions.append(continuous_action.astype(np.float32, copy=True))
        return (continuous_action >= self.threshold).astype(np.int32)

    def diagnostics(self) -> dict[str, float]:
        if not self._continuous_actions:
            return {}
        actions = np.stack(self._continuous_actions)
        decoded = actions >= self.threshold
        flat = actions.reshape(-1)
        return {
            "continuous_action_mean": float(np.mean(flat)),
            "continuous_action_std": float(np.std(flat)),
            "continuous_action_min": float(np.min(flat)),
            "continuous_action_p05": float(np.quantile(flat, 0.05)),
            "continuous_action_p25": float(np.quantile(flat, 0.25)),
            "continuous_action_p50": float(np.quantile(flat, 0.50)),
            "continuous_action_p75": float(np.quantile(flat, 0.75)),
            "continuous_action_p95": float(np.quantile(flat, 0.95)),
            "continuous_action_max": float(np.max(flat)),
            "raw_action_ones_per_step": float(np.mean(np.sum(decoded, axis=1))),
            "raw_action_activation_rate": float(np.mean(decoded)),
            "raw_all_zero_action_pct": float(
                100.0 * np.mean(np.sum(decoded, axis=1) == 0)
            ),
        }


def make_env(env_class: Any, args: argparse.Namespace):
    env = env_class(
        num_machines=args.num_machines,
        horizon=args.horizon,
        reward_is_negative_cost=True,
        seed=args.seed,
        env_name=args.env_name,
    )
    env.seed(args.seed)
    env.action_space.seed(args.seed)
    env.observation_space.seed(args.seed)
    return env


def make_agent(modules: dict[str, Any], args: argparse.Namespace, env: Any):
    config = modules["config_class"](
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        discount=args.discount,
        tau=args.tau,
        policy_noise=args.policy_noise,
        noise_clip=args.noise_clip,
        policy_freq=args.policy_freq,
        alpha=args.alpha,
        hidden_dims=tuple(args.hidden_dims),
        device=args.device,
    )
    return modules["agent_class"](
        seed=args.seed,
        observations=env.observation_space.sample()[np.newaxis],
        actions=env.action_space.sample()[np.newaxis].astype(np.float32),
        config=config,
    )


def checkpoint_label(path: Path) -> str:
    if path.name == "best":
        return f"{path.parent.parent.name}_{path.name}"
    return path.name


def load_actor(agent: Any, checkpoint_dir: Path) -> None:
    actor_path = checkpoint_dir / "actor.pt"
    try:
        state_dict = torch.load(
            actor_path,
            map_location=agent.device,
            weights_only=True,
        )
    except TypeError:
        state_dict = torch.load(actor_path, map_location=agent.device)
    agent.actor.load_state_dict(state_dict)
    agent.load_checkpoint_metadata(str(checkpoint_dir))
    agent.actor.eval()
    agent.load_state_normalization(str(checkpoint_dir))


def main() -> None:
    script_path = Path(__file__).resolve()
    in_repo_root = script_path.parents[1]
    default_repo = (
        in_repo_root
        if (in_repo_root / "td3bc_machine.py").is_file()
        else script_path.parents[2] / "TD3BC_machine"
    )
    parser = argparse.ArgumentParser(
        description="Sweep action-decoding thresholds for saved gamma-v3 TD3+BC checkpoints."
    )
    parser.add_argument("--repo_root", type=Path, default=default_repo)
    parser.add_argument("--checkpoint_dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--thresholds", type=parse_thresholds, default=parse_thresholds("0.1,0.2,0.3,0.4,0.5"))
    parser.add_argument("--env_name", default="gamma_v3_hetero_cs25n_m20")
    parser.add_argument("--num_machines", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--policy_path", type=Path, default=None)
    parser.add_argument("--extra_policy_paths", type=Path, nargs="*", default=None)
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--actor_lr", type=float, default=1e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--policy_noise", type=float, default=0.2)
    parser.add_argument("--noise_clip", type=float, default=0.5)
    parser.add_argument("--policy_freq", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    modules = load_modules(args.repo_root.resolve())
    evaluation = modules["evaluation_module"]
    env_class = modules["env_module"].MachineMaintenanceEnv

    reference_policy = None
    if args.policy_path:
        reference_policy = evaluation.load_reference_policy(str(args.policy_path))
    extra_reference_policies = {}
    for policy_path in args.extra_policy_paths or []:
        policy = evaluation.load_reference_policy(str(policy_path))
        if isinstance(policy, dict) and policy.get("policy_type") == "component_threshold":
            label = f"t{int(policy.get('threshold', 2))}"
        elif isinstance(policy, dict) and policy.get("policy_type") == "opportunity_two_threshold":
            label = f"t{int(policy['trigger'])}_o{int(policy['opportunity_threshold'])}"
        else:
            label = policy_path.stem
        extra_reference_policies[label] = policy

    rows = []
    for checkpoint_dir in args.checkpoint_dirs:
        checkpoint_dir = checkpoint_dir.resolve()
        if not (checkpoint_dir / "actor.pt").is_file():
            raise FileNotFoundError(f"actor checkpoint not found: {checkpoint_dir / 'actor.pt'}")

        load_env = make_env(env_class, args)
        agent = make_agent(modules, args, load_env)
        load_actor(agent, checkpoint_dir)
        load_env.close()

        for threshold in args.thresholds:
            print(
                f"[EVAL] checkpoint={checkpoint_label(checkpoint_dir)} "
                f"threshold={threshold:.3f} episodes={args.episodes}",
                flush=True,
            )
            env = make_env(env_class, args)
            thresholded_agent = ThresholdedAgent(agent, threshold)
            result = evaluation.evaluate(
                thresholded_agent,
                env,
                args.episodes,
                discount=args.discount,
                reference_policy=reference_policy,
                extra_reference_policies=extra_reference_policies,
                env_name=args.env_name,
            )
            env.close()
            result.update(thresholded_agent.diagnostics())
            result.update({
                "checkpoint_label": checkpoint_label(checkpoint_dir),
                "checkpoint_dir": str(checkpoint_dir),
                "action_threshold": float(threshold),
                "episodes": int(args.episodes),
                "evaluation_seed": int(args.seed),
                "action_representation": agent.action_representation,
                "state_normalization_loaded": bool(agent.state_mean is not None),
            })
            rows.append(result)

    ranked = sorted(
        rows,
        key=lambda row: (
            float(row.get("discounted_cost", float("inf"))),
            float(row["action_threshold"]),
        ),
    )
    payload = {
        "experiment": "gamma_v3_td3bc_action_threshold_sweep",
        "environment": args.env_name,
        "num_machines": args.num_machines,
        "horizon": args.horizon,
        "discount": args.discount,
        "episodes_per_setting": args.episodes,
        "evaluation_seed": args.seed,
        "thresholds": args.thresholds,
        "checkpoints": [str(path.resolve()) for path in args.checkpoint_dirs],
        "rows": rows,
        "ranking": [
            {
                "checkpoint_label": row["checkpoint_label"],
                "action_threshold": row["action_threshold"],
                "discounted_cost": row.get("discounted_cost"),
                "discounted_cost_std": row.get("discounted_cost_std"),
                "cost": row.get("cost"),
                "cost_std": row.get("cost_std"),
                "raw_action_activation_rate": row.get("raw_action_activation_rate"),
                "raw_all_zero_action_pct": row.get("raw_all_zero_action_pct"),
                "corrections": row.get("corrections"),
            }
            for row in ranked
        ],
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["ranking"], indent=2), flush=True)
    print(f"[WROTE] {args.output_json.resolve()}", flush=True)


if __name__ == "__main__":
    main()
