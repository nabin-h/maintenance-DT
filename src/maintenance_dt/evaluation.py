import pickle
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Optional

import gym
import numpy as np
import torch
import tqdm

from maintenance_dt.environment import DEFAULT_ENV_NAME, get_env_spec, project_action, split_observation


def load_reference_policy(policy_path: str):
    with open(policy_path, "rb") as f:
        data = pickle.load(f)
    return data


def reference_action_for_state(reference_policy, state_key, action_dim: int) -> np.ndarray:
    if reference_policy is None:
        return np.zeros(action_dim, dtype=np.int32)
    policy_type = reference_policy.get("policy_type", "table") if isinstance(reference_policy, dict) else "table"
    if policy_type == "component_threshold":
        threshold = int(reference_policy.get("threshold", 2))
        component_state_key = tuple(state_key[:action_dim])
        return np.asarray([1 if int(s) >= threshold else 0 for s in component_state_key], dtype=np.int32)
    if policy_type == "opportunity_two_threshold":
        trigger = int(reference_policy["trigger"])
        opportunity_threshold = int(reference_policy["opportunity_threshold"])
        component_states = np.asarray(state_key[:action_dim], dtype=np.int32)
        if np.any(component_states >= trigger):
            return (component_states >= opportunity_threshold).astype(np.int32)
        return np.zeros(action_dim, dtype=np.int32)
    policy_table = reference_policy.get("policy", {}) if isinstance(reference_policy, dict) else reference_policy
    if state_key in policy_table:
        return np.asarray(policy_table.get(state_key, (0,) * action_dim), dtype=np.int32)
    component_state_key = tuple(state_key[:action_dim])
    return np.asarray(policy_table.get(component_state_key, (0,) * action_dim), dtype=np.int32)


def _reference_suffix(label: str, policy) -> Optional[str]:
    if label == "__main__":
        if isinstance(policy, dict) and policy.get("policy_type") == "component_threshold":
            return f"t{int(policy.get('threshold', 2))}"
        if isinstance(policy, dict) and policy.get("policy_type") == "opportunity_two_threshold":
            return (
                f"t{int(policy['trigger'])}_o"
                f"{int(policy['opportunity_threshold'])}"
            )
        return None
    if isinstance(policy, dict) and policy.get("policy_type") == "component_threshold":
        return f"t{int(policy.get('threshold', 2))}"
    if isinstance(policy, dict) and policy.get("policy_type") == "opportunity_two_threshold":
        return (
            f"t{int(policy['trigger'])}_o"
            f"{int(policy['opportunity_threshold'])}"
        )
    return label


def is_critical_opportunity_context(policy, state_key, action_dim: int) -> bool:
    if not isinstance(policy, dict) or policy.get("policy_type") != "opportunity_two_threshold":
        return False
    component_states = np.asarray(state_key[:action_dim], dtype=np.int32)
    trigger = int(policy["trigger"])
    opportunity_threshold = int(policy["opportunity_threshold"])
    return bool(
        component_states.size
        and component_states.max() == trigger
        and np.any(component_states == opportunity_threshold)
    )


def _add_critical_match_stats(summary: dict, tracker: dict, policy) -> None:
    if not isinstance(policy, dict) or policy.get("policy_type") != "opportunity_two_threshold":
        return
    count = int(tracker["critical_context_count"])
    summary["critical_context_count"] = count
    summary["raw_critical_full_match_pct"] = (
        100.0 * tracker["critical_raw_full_match_count"] / count if count else None
    )
    summary["projected_critical_full_match_pct"] = (
        100.0 * tracker["critical_projected_full_match_count"] / count
        if count else None
    )


def _summarize_stats(stats: Dict[str, list]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    for key, values in stats.items():
        arr = np.asarray(values, dtype=np.float64)
        summary[key] = float(np.mean(arr))
        summary[f"{key}_std"] = float(np.std(arr))

    # Keep the short names comparable across baseline and DT result files.
    if "discounted_return" in summary:
        if "return" in summary:
            summary["undiscounted_return"] = summary["return"]
            summary["undiscounted_return_std"] = summary["return_std"]
        summary["return"] = summary["discounted_return"]
        summary["return_std"] = summary["discounted_return_std"]
    if "discounted_cost" in summary:
        if "cost" in summary:
            summary["undiscounted_cost"] = summary["cost"]
            summary["undiscounted_cost_std"] = summary["cost_std"]
        summary["cost"] = summary["discounted_cost"]
        summary["cost_std"] = summary["discounted_cost_std"]
    return summary


def _add_match_stats(summary: Dict[str, float],
                     projected_full_matches: list,
                     projected_match_dist_acc,
                     raw_full_matches: list,
                     raw_match_dist_acc,
                     num_episodes: int) -> None:
    if projected_full_matches:
        projected_full_matches_arr = np.asarray(projected_full_matches, dtype=np.float64)
        projected_mean = float(np.mean(projected_full_matches_arr))
        projected_std = float(np.std(projected_full_matches_arr))
        summary["full_match_pct"] = projected_mean
        summary["full_match_pct_std"] = projected_std
        summary["projected_full_match_pct"] = projected_mean
        summary["projected_full_match_pct_std"] = projected_std
        summary["match_distribution"] = (projected_match_dist_acc / num_episodes).tolist()
        summary["projected_match_distribution"] = summary["match_distribution"]

    if raw_full_matches:
        raw_full_matches_arr = np.asarray(raw_full_matches, dtype=np.float64)
        summary["raw_full_match_pct"] = float(np.mean(raw_full_matches_arr))
        summary["raw_full_match_pct_std"] = float(np.std(raw_full_matches_arr))
        summary["raw_match_distribution"] = (raw_match_dist_acc / num_episodes).tolist()


def sample_dt_action(model,
                     state_history,
                     action_history,
                     rtg_history,
                     timestep_history,
                     device: str) -> np.ndarray:
    states_tensor = torch.tensor(np.asarray(state_history[-model.max_len:], dtype=np.float32), device=device)
    actions_tensor = torch.tensor(np.asarray(action_history[-model.max_len:], dtype=np.float32), device=device)
    rtgs_tensor = torch.tensor(np.asarray(rtg_history[-model.max_len:], dtype=np.float32), device=device)
    timesteps_tensor = torch.tensor(np.asarray(timestep_history[-model.max_len:], dtype=np.int64), device=device)
    with torch.no_grad():
        raw_action = model.get_action(states_tensor, actions_tensor, rtgs_tensor, timesteps_tensor)
    return raw_action.detach().cpu().numpy().astype(np.int32)


def sample_dt_actions_batch(model,
                            state_histories,
                            action_histories,
                            rtg_histories,
                            timestep_histories,
                            device: str) -> np.ndarray:
    """Predict one action for each variable-length history in a single call."""
    batch_size = len(state_histories)
    if batch_size == 0:
        return np.empty((0, int(model.act_dim)), dtype=np.int32)
    if not (
        len(action_histories)
        == len(rtg_histories)
        == len(timestep_histories)
        == batch_size
    ):
        raise ValueError("All batched history collections must have the same length.")

    context_len = int(model.max_len)
    state_dim = int(model.state_dim)
    action_dim = int(model.act_dim)
    states = np.zeros((batch_size, context_len, state_dim), dtype=np.float32)
    actions = np.zeros((batch_size, context_len, action_dim), dtype=np.float32)
    rtgs = np.zeros((batch_size, context_len), dtype=np.float32)
    timesteps = np.zeros((batch_size, context_len), dtype=np.int64)
    mask = np.zeros((batch_size, context_len), dtype=np.float32)

    for row in range(batch_size):
        valid = min(context_len, len(state_histories[row]))
        if valid < 1:
            raise ValueError("Every rollout history must contain at least one state.")
        states[row, -valid:] = np.asarray(
            state_histories[row][-valid:], dtype=np.float32
        )
        actions[row, -valid:] = np.asarray(
            action_histories[row][-valid:], dtype=np.float32
        )
        rtgs[row, -valid:] = np.asarray(rtg_histories[row][-valid:], dtype=np.float32)
        timesteps[row, -valid:] = np.asarray(
            timestep_histories[row][-valid:], dtype=np.int64
        )
        mask[row, -valid:] = 1.0

    with torch.inference_mode():
        logits = model(
            torch.as_tensor(states, device=device),
            torch.as_tensor(actions, device=device),
            torch.as_tensor(rtgs, device=device),
            torch.as_tensor(timesteps, device=device),
            attention_mask=torch.as_tensor(mask, device=device),
        )[:, -1]
        sampled_actions = (torch.sigmoid(logits) > 0.5).to(torch.int32)
    return sampled_actions.cpu().numpy()


def evaluate_dt_model_batched(model,
                              env_factory: Callable[[int], gym.Env],
                              num_episodes: int,
                              desired_return: float,
                              eval_seed: int,
                              eval_batch_size: int,
                              eval_env_workers: int = 1,
                              state_scale: float = 1.0,
                              return_scale: float = 1.0,
                              discount: float = 0.95,
                              reference_policy: Optional[Dict[tuple, tuple]] = None,
                              extra_reference_policies: Optional[Dict[str, Dict[tuple, tuple]]] = None,
                              device: str = "cpu",
                              show_progress: bool = False,
                              progress_desc: Optional[str] = None,
                              env_name: str = DEFAULT_ENV_NAME,
                              diagnostic_state: Optional[int] = None) -> Dict[str, float]:
    """Evaluate independent seeded episodes with batched model inference.

    Each episode uses ``eval_seed + episode_index``. Reusing the same base seed
    at every checkpoint therefore supplies common random numbers for checkpoint
    comparison. Environment transitions can be dispatched to a small thread
    pool, while all active policies share one GPU forward pass per timestep.
    """
    if num_episodes < 1:
        raise ValueError("num_episodes must be positive.")
    if eval_batch_size < 1:
        raise ValueError("eval_batch_size must be positive.")
    if eval_env_workers < 1:
        raise ValueError("eval_env_workers must be positive.")

    stats = {"return": [], "length": []}
    action_sum = []
    diagnostic_state_decisions = 0
    diagnostic_state_raw_maintenance = 0
    diagnostic_state_executed_maintenance = 0
    all_reference_policies = {}
    if reference_policy is not None:
        all_reference_policies["__main__"] = reference_policy
    if extra_reference_policies:
        all_reference_policies.update(extra_reference_policies)
    match_trackers = {
        label: {
            "projected_full_matches": [],
            "raw_full_matches": [],
            "projected_match_dist_acc": None,
            "raw_match_dist_acc": None,
            "critical_context_count": 0,
            "critical_raw_full_match_count": 0,
            "critical_projected_full_match_count": 0,
        }
        for label in all_reference_policies
    }

    action_dim = int(model.act_dim)
    env_spec = get_env_spec(env_name)
    failed_state = int(env_spec["failed_state"])
    enforce_zero = bool(env_spec.get("enforce_zero_no_maintenance", False))
    progress = (
        tqdm.tqdm(total=num_episodes, desc=progress_desc or "Evaluating", leave=False)
        if show_progress else None
    )

    try:
        for batch_start in range(0, num_episodes, eval_batch_size):
            batch_stop = min(batch_start + eval_batch_size, num_episodes)
            records = []
            for episode_index in range(batch_start, batch_stop):
                episode_seed = int(eval_seed) + episode_index
                env = env_factory(episode_seed)
                observation = env.reset()
                state = np.asarray(observation, dtype=np.int32)
                projected_match_dist = {
                    label: np.zeros(action_dim + 1, dtype=np.float64)
                    for label in all_reference_policies
                }
                raw_match_dist = {
                    label: np.zeros(action_dim + 1, dtype=np.float64)
                    for label in all_reference_policies
                }
                for label in all_reference_policies:
                    if match_trackers[label]["projected_match_dist_acc"] is None:
                        match_trackers[label]["projected_match_dist_acc"] = np.zeros(
                            action_dim + 1, dtype=np.float64
                        )
                        match_trackers[label]["raw_match_dist_acc"] = np.zeros(
                            action_dim + 1, dtype=np.float64
                        )
                records.append({
                    "env": env,
                    "state": state,
                    "t": 0,
                    "done": False,
                    "discounted_return": 0.0,
                    "discounted_cost": 0.0,
                    "corrections": 0,
                    "maintenance_at_zero": 0,
                    "no_maintenance_at_failure": 0,
                    "other_projection_corrections": 0,
                    "steps": 0,
                    "state_history": [
                        (state.astype(np.float32) / float(state_scale)).tolist()
                    ],
                    "action_history": [np.zeros(action_dim, dtype=np.int32).tolist()],
                    "rtg_history": [float(desired_return) / float(return_scale)],
                    "timestep_history": [0],
                    "projected_full_match_count": {
                        label: 0 for label in all_reference_policies
                    },
                    "raw_full_match_count": {
                        label: 0 for label in all_reference_policies
                    },
                    "projected_match_dist": projected_match_dist,
                    "raw_match_dist": raw_match_dist,
                    "final_info": None,
                })

            worker_count = min(eval_env_workers, len(records))
            executor = (
                ThreadPoolExecutor(max_workers=worker_count)
                if worker_count > 1 else None
            )
            try:
                while any(not record["done"] for record in records):
                    active = [record for record in records if not record["done"]]
                    raw_actions = sample_dt_actions_batch(
                        model,
                        [record["state_history"] for record in active],
                        [record["action_history"] for record in active],
                        [record["rtg_history"] for record in active],
                        [record["timestep_history"] for record in active],
                        device=device,
                    )
                    projected_actions = []
                    for record, raw_action in zip(active, raw_actions):
                        state = record["state"]
                        state_for_match = np.asarray(state, dtype=np.int32)
                        action_arr = project_action(
                            state, raw_action, env_name=env_name
                        ).astype(np.float32)
                        projected_actions.append(action_arr)
                        component_states, _ = split_observation(
                            state,
                            num_machines=action_dim,
                            env_name=env_name,
                        )
                        if diagnostic_state is not None:
                            at_diagnostic_state = component_states == diagnostic_state
                            diagnostic_state_decisions += int(
                                np.sum(at_diagnostic_state)
                            )
                            diagnostic_state_raw_maintenance += int(
                                np.sum(at_diagnostic_state & (raw_action == 1))
                            )
                            diagnostic_state_executed_maintenance += int(
                                np.sum(at_diagnostic_state & (action_arr == 1))
                            )
                        maintenance_at_zero = (
                            int(np.sum((component_states == 0) & (raw_action == 1)))
                            if enforce_zero else 0
                        )
                        no_maintenance_at_failure = int(
                            np.sum(
                                (component_states == failed_state)
                                & (raw_action == 0)
                            )
                        )
                        corrections = int(
                            np.sum(raw_action != action_arr.astype(np.int32))
                        )
                        record["corrections"] += corrections
                        record["maintenance_at_zero"] += maintenance_at_zero
                        record["no_maintenance_at_failure"] += (
                            no_maintenance_at_failure
                        )
                        record["other_projection_corrections"] += max(
                            0,
                            corrections
                            - maintenance_at_zero
                            - no_maintenance_at_failure,
                        )
                        action_sum.append(action_arr)

                        state_key = tuple(state_for_match.tolist())
                        for label, policy in all_reference_policies.items():
                            optimal_action = reference_action_for_state(
                                policy, state_key, action_dim
                            )
                            raw_correct = int(np.sum(raw_action == optimal_action))
                            projected_correct = int(
                                np.sum(action_arr.astype(np.int32) == optimal_action)
                            )
                            record["raw_match_dist"][label][raw_correct] += 1
                            record["projected_match_dist"][label][projected_correct] += 1
                            record["raw_full_match_count"][label] += int(
                                raw_correct == action_dim
                            )
                            record["projected_full_match_count"][label] += int(
                                projected_correct == action_dim
                            )
                            if is_critical_opportunity_context(
                                policy, state_key, action_dim
                            ):
                                match_trackers[label]["critical_context_count"] += 1
                                match_trackers[label][
                                    "critical_raw_full_match_count"
                                ] += int(raw_correct == action_dim)
                                match_trackers[label][
                                    "critical_projected_full_match_count"
                                ] += int(projected_correct == action_dim)

                    step_inputs = list(zip(
                        [record["env"] for record in active], projected_actions
                    ))
                    if executor is None:
                        step_results = [env.step(action) for env, action in step_inputs]
                    else:
                        step_results = list(executor.map(
                            lambda item: item[0].step(item[1]), step_inputs
                        ))

                    for record, action_arr, step_result in zip(
                        active, projected_actions, step_results
                    ):
                        observation, reward, done, info = step_result
                        cost = float(-reward)
                        timestep = int(record["t"])
                        record["discounted_return"] += (
                            discount ** timestep
                        ) * float(reward)
                        record["discounted_cost"] += (discount ** timestep) * cost
                        next_rtg = 0.0 if discount == 0 else (
                            (
                                record["rtg_history"][-1] * float(return_scale)
                                - float(reward)
                            )
                            / (discount * float(return_scale))
                        )
                        next_state = np.asarray(observation, dtype=np.int32)
                        record["action_history"][-1] = (
                            action_arr.astype(np.int32).tolist()
                        )
                        record["state_history"].append(
                            (
                                next_state.astype(np.float32)
                                / float(state_scale)
                            ).tolist()
                        )
                        record["action_history"].append(
                            np.zeros(action_dim, dtype=np.int32).tolist()
                        )
                        record["rtg_history"].append(float(next_rtg))
                        record["timestep_history"].append(timestep + 1)
                        record["state"] = next_state
                        record["steps"] += 1
                        record["t"] = timestep + 1
                        record["done"] = bool(done)
                        if done:
                            record["final_info"] = info
                            if progress is not None:
                                progress.update(1)
            finally:
                if executor is not None:
                    executor.shutdown(wait=True)

            for record in records:
                info = record["final_info"]
                if not info or "episode" not in info:
                    raise RuntimeError("Evaluation environment ended without episode info.")
                for key, value in info["episode"].items():
                    stats.setdefault(key, []).append(value)
                stats.setdefault("discounted_return", []).append(
                    record["discounted_return"]
                )
                stats.setdefault("discounted_cost", []).append(
                    record["discounted_cost"]
                )
                stats.setdefault("corrections", []).append(float(record["corrections"]))
                stats.setdefault("raw_invalid_action_count", []).append(
                    float(record["corrections"])
                )
                total_action_decisions = record["steps"] * action_dim
                stats.setdefault("raw_invalid_action_rate", []).append(
                    float(record["corrections"]) / total_action_decisions
                    if total_action_decisions else np.nan
                )
                stats.setdefault("invalid_maintenance_at_zero_count", []).append(
                    float(record["maintenance_at_zero"])
                )
                stats.setdefault("invalid_no_maintenance_at_failure_count", []).append(
                    float(record["no_maintenance_at_failure"])
                )
                stats.setdefault("other_projection_correction_count", []).append(
                    float(record["other_projection_corrections"])
                )
                if record["steps"] > 0:
                    for label in all_reference_policies:
                        match_trackers[label]["raw_full_matches"].append(
                            100.0
                            * record["raw_full_match_count"][label]
                            / record["steps"]
                        )
                        match_trackers[label]["projected_full_matches"].append(
                            100.0
                            * record["projected_full_match_count"][label]
                            / record["steps"]
                        )
                        match_trackers[label]["raw_match_dist_acc"] += record[
                            "raw_match_dist"
                        ][label]
                        match_trackers[label]["projected_match_dist_acc"] += record[
                            "projected_match_dist"
                        ][label]
    finally:
        if progress is not None:
            progress.close()

    summary = _summarize_stats(stats)
    summary["evaluation_seed"] = int(eval_seed)
    summary["evaluation_batch_size"] = int(eval_batch_size)
    summary["evaluation_environment_workers"] = int(eval_env_workers)

    if diagnostic_state is not None:
        summary["diagnostic_state"] = int(diagnostic_state)
        summary["diagnostic_state_decision_count"] = diagnostic_state_decisions
        summary["diagnostic_state_raw_maintenance_count"] = (
            diagnostic_state_raw_maintenance
        )
        summary["diagnostic_state_executed_maintenance_count"] = (
            diagnostic_state_executed_maintenance
        )
        summary["diagnostic_state_raw_maintenance_rate"] = (
            diagnostic_state_raw_maintenance / diagnostic_state_decisions
            if diagnostic_state_decisions else None
        )
        summary["diagnostic_state_executed_maintenance_rate"] = (
            diagnostic_state_executed_maintenance / diagnostic_state_decisions
            if diagnostic_state_decisions else None
        )

    if action_sum:
        stacked_actions = np.stack(action_sum)
        per_step_ones = np.sum(stacked_actions, axis=-1)
        summary["action_ones_per_step"] = float(np.mean(per_step_ones))
        summary["action_ones_per_step_std"] = float(np.std(per_step_ones))
        activation = np.mean(stacked_actions, axis=-1)
        summary["action_activation_rate"] = float(np.mean(activation))
        summary["action_activation_rate_std"] = float(np.std(activation))

    for label, policy in all_reference_policies.items():
        tmp = {}
        _add_match_stats(
            tmp,
            match_trackers[label]["projected_full_matches"],
            match_trackers[label]["projected_match_dist_acc"],
            match_trackers[label]["raw_full_matches"],
            match_trackers[label]["raw_match_dist_acc"],
            num_episodes,
        )
        _add_critical_match_stats(tmp, match_trackers[label], policy)
        suffix = _reference_suffix(label, policy)
        if label == "__main__":
            summary.update(tmp)
            if suffix:
                for key, value in tmp.items():
                    if key.endswith("_std"):
                        summary[f"{key[:-4]}_{suffix}_std"] = value
                    else:
                        summary[f"{key}_{suffix}"] = value
        elif suffix:
            for key, value in tmp.items():
                if key.endswith("_std"):
                    summary[f"{key[:-4]}_{suffix}_std"] = value
                else:
                    summary[f"{key}_{suffix}"] = value
    return summary


def evaluate_dt_model(model,
                      env: gym.Env,
                      num_episodes: int,
                      desired_return: float,
                      state_scale: float = 1.0,
                      return_scale: float = 1.0,
                      discount: float = 0.95,
                      reference_policy: Optional[Dict[tuple, tuple]] = None,
                      extra_reference_policies: Optional[Dict[str, Dict[tuple, tuple]]] = None,
                      device: str = "cpu",
                      show_progress: bool = False,
                      progress_desc: Optional[str] = None,
                      env_name: str = DEFAULT_ENV_NAME,
                      diagnostic_state: Optional[int] = None) -> Dict[str, float]:
    stats = {"return": [], "length": []}
    action_sum = []
    diagnostic_state_decisions = 0
    diagnostic_state_raw_maintenance = 0
    diagnostic_state_executed_maintenance = 0
    all_reference_policies = {}
    if reference_policy is not None:
        all_reference_policies["__main__"] = reference_policy
    if extra_reference_policies:
        all_reference_policies.update(extra_reference_policies)
    match_trackers = {}
    for label in all_reference_policies:
        match_trackers[label] = {
            "projected_full_matches": [],
            "raw_full_matches": [],
            "projected_match_dist_acc": None,
            "raw_match_dist_acc": None,
            "critical_context_count": 0,
            "critical_raw_full_match_count": 0,
            "critical_projected_full_match_count": 0,
        }

    action_dim = int(model.act_dim)
    env_spec = get_env_spec(env_name)
    failed_state = int(env_spec["failed_state"])
    enforce_zero = bool(env_spec.get("enforce_zero_no_maintenance", False))

    episode_iterator = range(num_episodes)
    if show_progress:
        episode_iterator = tqdm.trange(num_episodes, desc=progress_desc or "Evaluating", leave=False)

    for _ in episode_iterator:
        observation, done = env.reset(), False
        state = np.asarray(observation, dtype=np.int32)
        t = 0
        discounted_return = 0.0
        discounted_cost = 0.0
        episode_corrections = 0
        episode_maintenance_at_zero = 0
        episode_no_maintenance_at_failure = 0
        episode_other_projection_corrections = 0
        projected_full_match_count = {}
        raw_full_match_count = {}
        episode_steps = 0

        state_history = [(state.astype(np.float32) / float(state_scale)).tolist()]
        action_history = [np.zeros(action_dim, dtype=np.int32).tolist()]
        rtg_history = [float(desired_return) / float(return_scale)]
        timestep_history = [0]

        episode_projected_match_dist = {}
        episode_raw_match_dist = {}
        for label in all_reference_policies:
            projected_full_match_count[label] = 0
            raw_full_match_count[label] = 0
            episode_projected_match_dist[label] = np.zeros(action_dim + 1, dtype=np.float64)
            episode_raw_match_dist[label] = np.zeros(action_dim + 1, dtype=np.float64)
            if match_trackers[label]["projected_match_dist_acc"] is None:
                match_trackers[label]["projected_match_dist_acc"] = np.zeros(action_dim + 1, dtype=np.float64)
                match_trackers[label]["raw_match_dist_acc"] = np.zeros(action_dim + 1, dtype=np.float64)

        while not done:
            state_for_match = np.asarray(state, dtype=np.int32)
            raw_action_arr = sample_dt_action(
                model,
                state_history,
                action_history,
                rtg_history,
                timestep_history,
                device=device,
            )
            action_arr = project_action(
                state, raw_action_arr, env_name=env_name
            ).astype(np.float32)
            component_states, _ = split_observation(
                state,
                num_machines=action_dim,
                env_name=env_name,
            )
            if diagnostic_state is not None:
                at_diagnostic_state = component_states == diagnostic_state
                diagnostic_state_decisions += int(np.sum(at_diagnostic_state))
                diagnostic_state_raw_maintenance += int(
                    np.sum(at_diagnostic_state & (raw_action_arr == 1))
                )
                diagnostic_state_executed_maintenance += int(
                    np.sum(at_diagnostic_state & (action_arr == 1))
                )
            maintenance_at_zero = 0
            if enforce_zero:
                maintenance_at_zero = int(
                    np.sum((component_states == 0) & (raw_action_arr == 1))
                )
            no_maintenance_at_failure = int(
                np.sum((component_states == failed_state) & (raw_action_arr == 0))
            )
            corrections = int(
                np.sum(raw_action_arr != action_arr.astype(np.int32))
            )
            episode_corrections += corrections
            episode_maintenance_at_zero += maintenance_at_zero
            episode_no_maintenance_at_failure += no_maintenance_at_failure
            episode_other_projection_corrections += max(
                0,
                corrections - maintenance_at_zero - no_maintenance_at_failure,
            )
            action_sum.append(action_arr)

            observation, reward, done, info = env.step(action_arr)
            cost = float(-reward)
            discounted_return += (discount ** t) * float(reward)
            discounted_cost += (discount ** t) * cost

            state_key = tuple(state_for_match.tolist())
            for label, policy in all_reference_policies.items():
                optimal_action = reference_action_for_state(policy, state_key, action_dim)
                raw_correct_actions = int(np.sum(raw_action_arr == optimal_action))
                projected_correct_actions = int(np.sum(action_arr.astype(np.int32) == optimal_action))
                episode_raw_match_dist[label][raw_correct_actions] += 1
                episode_projected_match_dist[label][projected_correct_actions] += 1
                if raw_correct_actions == action_dim:
                    raw_full_match_count[label] += 1
                if projected_correct_actions == action_dim:
                    projected_full_match_count[label] += 1
                if is_critical_opportunity_context(policy, state_key, action_dim):
                    match_trackers[label]["critical_context_count"] += 1
                    match_trackers[label]["critical_raw_full_match_count"] += int(
                        raw_correct_actions == action_dim
                    )
                    match_trackers[label]["critical_projected_full_match_count"] += int(
                        projected_correct_actions == action_dim
                    )

            next_rtg = 0.0 if discount == 0 else (
                (rtg_history[-1] * float(return_scale) - float(reward))
                / (discount * float(return_scale))
            )

            state = np.asarray(observation, dtype=np.int32)
            action_history[-1] = action_arr.astype(np.int32).tolist()
            state_history.append((state.astype(np.float32) / float(state_scale)).tolist())
            action_history.append(np.zeros(action_dim, dtype=np.int32).tolist())
            rtg_history.append(float(next_rtg))
            timestep_history.append(t + 1)

            episode_steps += 1
            t += 1

        for key in info["episode"].keys():
            stats.setdefault(key, [])
            stats[key].append(info["episode"][key])
        stats.setdefault("discounted_return", [])
        stats["discounted_return"].append(discounted_return)
        stats.setdefault("discounted_cost", [])
        stats["discounted_cost"].append(discounted_cost)
        stats.setdefault("corrections", [])
        stats["corrections"].append(float(episode_corrections))
        stats.setdefault("raw_invalid_action_count", [])
        stats["raw_invalid_action_count"].append(float(episode_corrections))
        stats.setdefault("raw_invalid_action_rate", [])
        total_action_decisions = episode_steps * action_dim
        invalid_action_rate = (
            float(episode_corrections) / total_action_decisions if total_action_decisions > 0 else np.nan
        )
        stats["raw_invalid_action_rate"].append(invalid_action_rate)
        stats.setdefault("invalid_maintenance_at_zero_count", [])
        stats["invalid_maintenance_at_zero_count"].append(
            float(episode_maintenance_at_zero)
        )
        stats.setdefault("invalid_no_maintenance_at_failure_count", [])
        stats["invalid_no_maintenance_at_failure_count"].append(
            float(episode_no_maintenance_at_failure)
        )
        stats.setdefault("other_projection_correction_count", [])
        stats["other_projection_correction_count"].append(
            float(episode_other_projection_corrections)
        )

        if episode_steps > 0:
            for label in all_reference_policies:
                match_trackers[label]["raw_full_matches"].append(
                    (raw_full_match_count[label] / episode_steps) * 100.0
                )
                match_trackers[label]["projected_full_matches"].append(
                    (projected_full_match_count[label] / episode_steps) * 100.0
                )
                match_trackers[label]["raw_match_dist_acc"] += episode_raw_match_dist[label]
                match_trackers[label]["projected_match_dist_acc"] += episode_projected_match_dist[label]

    summary = _summarize_stats(stats)

    if diagnostic_state is not None:
        summary["diagnostic_state"] = int(diagnostic_state)
        summary["diagnostic_state_decision_count"] = diagnostic_state_decisions
        summary["diagnostic_state_raw_maintenance_count"] = diagnostic_state_raw_maintenance
        summary["diagnostic_state_executed_maintenance_count"] = (
            diagnostic_state_executed_maintenance
        )
        summary["diagnostic_state_raw_maintenance_rate"] = (
            diagnostic_state_raw_maintenance / diagnostic_state_decisions
            if diagnostic_state_decisions else None
        )
        summary["diagnostic_state_executed_maintenance_rate"] = (
            diagnostic_state_executed_maintenance / diagnostic_state_decisions
            if diagnostic_state_decisions else None
        )

    if action_sum:
        stacked_actions = np.stack(action_sum)
        per_step_ones = np.sum(stacked_actions, axis=-1)
        summary["action_ones_per_step"] = float(np.mean(per_step_ones))
        summary["action_ones_per_step_std"] = float(np.std(per_step_ones))
        activation = np.mean(stacked_actions, axis=-1)
        summary["action_activation_rate"] = float(np.mean(activation))
        summary["action_activation_rate_std"] = float(np.std(activation))

    for label, policy in all_reference_policies.items():
        tmp = {}
        _add_match_stats(
            tmp,
            match_trackers[label]["projected_full_matches"],
            match_trackers[label]["projected_match_dist_acc"],
            match_trackers[label]["raw_full_matches"],
            match_trackers[label]["raw_match_dist_acc"],
            num_episodes,
        )
        _add_critical_match_stats(tmp, match_trackers[label], policy)
        suffix = _reference_suffix(label, policy)
        if label == "__main__":
            summary.update(tmp)
            if suffix:
                for key, value in tmp.items():
                    if key.endswith("_std"):
                        base = key[:-4]
                        summary[f"{base}_{suffix}_std"] = value
                    else:
                        summary[f"{key}_{suffix}"] = value
        elif suffix:
            for key, value in tmp.items():
                if key.endswith("_std"):
                    base = key[:-4]
                    summary[f"{base}_{suffix}_std"] = value
                else:
                    summary[f"{key}_{suffix}"] = value

    return summary


def evaluate_policy_fn(policy_fn: Callable[[np.ndarray], np.ndarray],
                       env: gym.Env,
                       num_episodes: int,
                       discount: float = 0.95,
                       reference_policy: Optional[Dict[tuple, tuple]] = None,
                       extra_reference_policies: Optional[Dict[str, Dict[tuple, tuple]]] = None,
                       show_progress: bool = False,
                       progress_desc: Optional[str] = None,
                       env_name: str = DEFAULT_ENV_NAME,
                       policy_reset_fn: Optional[Callable[[], None]] = None) -> Dict[str, float]:
    stats = {"return": [], "length": []}
    action_sum = []
    all_reference_policies = {}
    if reference_policy is not None:
        all_reference_policies["__main__"] = reference_policy
    if extra_reference_policies:
        all_reference_policies.update(extra_reference_policies)
    match_trackers = {}
    for label in all_reference_policies:
        match_trackers[label] = {
            "projected_full_matches": [],
            "raw_full_matches": [],
            "projected_match_dist_acc": None,
            "raw_match_dist_acc": None,
            "critical_context_count": 0,
            "critical_raw_full_match_count": 0,
            "critical_projected_full_match_count": 0,
        }

    episode_iterator = range(num_episodes)
    if show_progress:
        episode_iterator = tqdm.trange(num_episodes, desc=progress_desc or "Evaluating", leave=False)

    for _ in episode_iterator:
        observation, done = env.reset(), False
        if policy_reset_fn is not None:
            policy_reset_fn()
        t = 0
        discounted_return = 0.0
        discounted_cost = 0.0
        episode_corrections = 0
        episode_steps = 0
        action_dim = int(np.asarray(env.action_space.sample()).shape[-1])
        projected_full_match_count = {}
        raw_full_match_count = {}
        episode_projected_match_dist = {}
        episode_raw_match_dist = {}
        for label in all_reference_policies:
            projected_full_match_count[label] = 0
            raw_full_match_count[label] = 0
            episode_projected_match_dist[label] = np.zeros(action_dim + 1, dtype=np.float64)
            episode_raw_match_dist[label] = np.zeros(action_dim + 1, dtype=np.float64)
            if match_trackers[label]["projected_match_dist_acc"] is None:
                match_trackers[label]["projected_match_dist_acc"] = np.zeros(action_dim + 1, dtype=np.float64)
                match_trackers[label]["raw_match_dist_acc"] = np.zeros(action_dim + 1, dtype=np.float64)

        while not done:
            state_for_match = np.asarray(observation, dtype=np.int32)
            raw_action = policy_fn(observation)
            raw_action_arr = np.asarray(raw_action, dtype=np.int32)
            action_arr = project_action(observation, raw_action_arr, env_name=env_name).astype(np.float32)
            episode_corrections += int(np.sum(raw_action_arr != action_arr.astype(np.int32)))
            action_sum.append(action_arr)

            observation, reward, done, info = env.step(action_arr)
            discounted_return += (discount ** t) * float(reward)
            discounted_cost += (discount ** t) * float(-reward)

            state_key = tuple(state_for_match.tolist())
            for label, policy in all_reference_policies.items():
                optimal_action = reference_action_for_state(policy, state_key, action_arr.shape[-1])
                raw_correct_actions = int(np.sum(raw_action_arr == optimal_action))
                projected_correct_actions = int(np.sum(action_arr.astype(np.int32) == optimal_action))
                episode_raw_match_dist[label][raw_correct_actions] += 1
                episode_projected_match_dist[label][projected_correct_actions] += 1
                if raw_correct_actions == action_arr.shape[-1]:
                    raw_full_match_count[label] += 1
                if projected_correct_actions == action_arr.shape[-1]:
                    projected_full_match_count[label] += 1
                if is_critical_opportunity_context(
                    policy, state_key, action_arr.shape[-1]
                ):
                    match_trackers[label]["critical_context_count"] += 1
                    match_trackers[label]["critical_raw_full_match_count"] += int(
                        raw_correct_actions == action_arr.shape[-1]
                    )
                    match_trackers[label]["critical_projected_full_match_count"] += int(
                        projected_correct_actions == action_arr.shape[-1]
                    )

            episode_steps += 1
            t += 1

        for key in info["episode"].keys():
            stats.setdefault(key, [])
            stats[key].append(info["episode"][key])
        stats.setdefault("discounted_return", [])
        stats["discounted_return"].append(discounted_return)
        stats.setdefault("discounted_cost", [])
        stats["discounted_cost"].append(discounted_cost)
        stats.setdefault("corrections", [])
        stats["corrections"].append(float(episode_corrections))
        stats.setdefault("raw_invalid_action_count", [])
        stats["raw_invalid_action_count"].append(float(episode_corrections))
        stats.setdefault("raw_invalid_action_rate", [])
        total_action_decisions = episode_steps * action_dim
        invalid_action_rate = (
            float(episode_corrections) / total_action_decisions if total_action_decisions > 0 else np.nan
        )
        stats["raw_invalid_action_rate"].append(invalid_action_rate)

        if episode_steps > 0:
            for label in all_reference_policies:
                match_trackers[label]["raw_full_matches"].append(
                    (raw_full_match_count[label] / episode_steps) * 100.0
                )
                match_trackers[label]["projected_full_matches"].append(
                    (projected_full_match_count[label] / episode_steps) * 100.0
                )
                match_trackers[label]["raw_match_dist_acc"] += episode_raw_match_dist[label]
                match_trackers[label]["projected_match_dist_acc"] += episode_projected_match_dist[label]

    summary = _summarize_stats(stats)

    if action_sum:
        stacked_actions = np.stack(action_sum)
        per_step_ones = np.sum(stacked_actions, axis=-1)
        summary["action_ones_per_step"] = float(np.mean(per_step_ones))
        summary["action_ones_per_step_std"] = float(np.std(per_step_ones))
        activation = np.mean(stacked_actions, axis=-1)
        summary["action_activation_rate"] = float(np.mean(activation))
        summary["action_activation_rate_std"] = float(np.std(activation))

    for label, policy in all_reference_policies.items():
        tmp = {}
        _add_match_stats(
            tmp,
            match_trackers[label]["projected_full_matches"],
            match_trackers[label]["projected_match_dist_acc"],
            match_trackers[label]["raw_full_matches"],
            match_trackers[label]["raw_match_dist_acc"],
            num_episodes,
        )
        _add_critical_match_stats(tmp, match_trackers[label], policy)
        suffix = _reference_suffix(label, policy)
        if label == "__main__":
            summary.update(tmp)
            if suffix:
                for key, value in tmp.items():
                    if key.endswith("_std"):
                        base = key[:-4]
                        summary[f"{base}_{suffix}_std"] = value
                    else:
                        summary[f"{key}_{suffix}"] = value
        elif suffix:
            for key, value in tmp.items():
                if key.endswith("_std"):
                    base = key[:-4]
                    summary[f"{base}_{suffix}_std"] = value
                else:
                    summary[f"{key}_{suffix}"] = value

    return summary
