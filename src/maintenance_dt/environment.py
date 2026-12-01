from typing import Dict, List, Optional, Sequence, Tuple

import gym
import numpy as np


DEFAULT_ENV_NAME = "gamma_v3"


_GAMMA_V3_P = np.array(
    [
        [0.792, 0.167, 0.029, 0.008, 0.003, 0.001, 0.000, 0.000, 0.000, 0.000],
        [0.000, 0.792, 0.167, 0.029, 0.008, 0.003, 0.001, 0.000, 0.000, 0.000],
        [0.000, 0.000, 0.792, 0.167, 0.029, 0.008, 0.003, 0.001, 0.000, 0.000],
        [0.000, 0.000, 0.000, 0.792, 0.167, 0.029, 0.008, 0.003, 0.001, 0.000],
        [0.000, 0.000, 0.000, 0.000, 0.792, 0.167, 0.029, 0.008, 0.003, 0.001],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.792, 0.167, 0.029, 0.008, 0.004],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.792, 0.167, 0.029, 0.012],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.792, 0.167, 0.041],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.792, 0.208],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.000],
    ],
    dtype=np.float64,
)

_GAMMA_V3_HETERO_SLOW_P = np.array(
    [
        [0.826, 0.150, 0.019, 0.004, 0.001, 0.000, 0.000, 0.000, 0.000, 0.000],
        [0.000, 0.826, 0.150, 0.019, 0.004, 0.001, 0.000, 0.000, 0.000, 0.000],
        [0.000, 0.000, 0.826, 0.150, 0.019, 0.004, 0.001, 0.000, 0.000, 0.000],
        [0.000, 0.000, 0.000, 0.826, 0.150, 0.019, 0.004, 0.001, 0.000, 0.000],
        [0.000, 0.000, 0.000, 0.000, 0.826, 0.150, 0.019, 0.004, 0.001, 0.000],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.826, 0.150, 0.019, 0.004, 0.001],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.826, 0.150, 0.019, 0.005],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.826, 0.150, 0.024],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.826, 0.174],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.000],
    ],
    dtype=np.float64,
)

_GAMMA_V3_HETERO_FAST_P = np.array(
    [
        [0.760, 0.179, 0.039, 0.013, 0.005, 0.002, 0.001, 0.000, 0.000, 0.001],
        [0.000, 0.760, 0.179, 0.039, 0.013, 0.005, 0.002, 0.001, 0.000, 0.001],
        [0.000, 0.000, 0.760, 0.179, 0.039, 0.013, 0.005, 0.002, 0.001, 0.001],
        [0.000, 0.000, 0.000, 0.760, 0.179, 0.039, 0.013, 0.005, 0.002, 0.002],
        [0.000, 0.000, 0.000, 0.000, 0.760, 0.179, 0.039, 0.013, 0.005, 0.004],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.760, 0.179, 0.039, 0.013, 0.009],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.760, 0.179, 0.039, 0.022],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.760, 0.179, 0.061],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.760, 0.240],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.000],
    ],
    dtype=np.float64,
)

ENV_SPECS: Dict[str, Dict[str, object]] = {
    "gamma_v3": {
        "state_values": np.arange(10, dtype=np.int32),
        "failed_state": 9,
        "transition_no_maintenance": _GAMMA_V3_P,
        "cpm_mode": "constant",
        "cpm_constant": 100.0,
        "ccm": 200.0,
        "cs": 100.0,
        "threshold": 6,
        "opportunity_trigger": 8,
        "opportunity_threshold": 5,
        "enforce_zero_no_maintenance": True,
        "operating_reward_intercept": 0.0,
        "operating_reward_slope": 2.0,
        "operating_cost_action0_only": True,
        "initialization_mode": "threshold_burnin",
        "initialization_thresholds": (5, 6, 7),
        "initialization_burnin_steps": 500,
        "vectorized_component_transitions": True,
        "degradation_model": {
            "type": "rounded_stationary_gamma_process_discretization",
            "shape_rate": 0.25,
            "scale": 1.0648447491773498,
            "failure_threshold": 9.0,
            "time_step": 1.0,
            "target_mttf": 35.0,
            "discrete_mttf": 34.979373761843966,
            "transition_decimals": 3,
        },
    },
}

ENV_SPECS["gamma_v3_cs500"] = {**ENV_SPECS["gamma_v3"], "cs": 500.0}
ENV_SPECS["gamma_v3_cs1000"] = {**ENV_SPECS["gamma_v3"], "cs": 1000.0}
ENV_SPECS["gamma_v3_cs25"] = {**ENV_SPECS["gamma_v3"], "cs": 25.0}
ENV_SPECS["gamma_v3_cs50"] = {**ENV_SPECS["gamma_v3"], "cs": 50.0}
ENV_SPECS["gamma_v3_cs100"] = {**ENV_SPECS["gamma_v3"], "cs": 100.0}
ENV_SPECS["gamma_v3_cs125"] = {**ENV_SPECS["gamma_v3"], "cs": 125.0}
ENV_SPECS["gamma_v3_cs200"] = {**ENV_SPECS["gamma_v3"], "cs": 200.0}
ENV_SPECS["gamma_v3_cs250"] = {**ENV_SPECS["gamma_v3"], "cs": 250.0}

_GAMMA_V3_HETERO_TRANSITIONS = {
    "slow": _GAMMA_V3_HETERO_SLOW_P,
    "medium": _GAMMA_V3_P,
    "fast": _GAMMA_V3_HETERO_FAST_P,
}
_GAMMA_V3_HETERO_DEGRADATION = {
    "type": "rounded_stationary_gamma_process_discretization_by_class",
    "shape_rate": 0.25,
    "failure_threshold": 9.0,
    "time_step": 1.0,
    "transition_decimals": 3,
    "classes": {
        "slow": {
            "target_mttf": 45.0,
            "discrete_mttf": 45.00672803223509,
            "scale": 0.8172328301090045,
        },
        "medium": {
            "target_mttf": 35.0,
            "discrete_mttf": 34.979373761843966,
            "scale": 1.0648447491773498,
        },
        "fast": {
            "target_mttf": 28.0,
            "discrete_mttf": 27.93229306110133,
            "scale": 1.3532621987341726,
        },
    },
}
ENV_SPECS["gamma_v3_hetero_cs5n_m20"] = {
    **ENV_SPECS["gamma_v3_cs100"],
    "transition_no_maintenance_by_class": _GAMMA_V3_HETERO_TRANSITIONS,
    "component_classes": ("slow",) * 7 + ("medium",) * 7 + ("fast",) * 6,
    "expected_num_machines": 20,
    "degradation_model": _GAMMA_V3_HETERO_DEGRADATION,
}
ENV_SPECS["gamma_v3_hetero_cs5n_m5"] = {
    **ENV_SPECS["gamma_v3_cs25"],
    "transition_no_maintenance_by_class": _GAMMA_V3_HETERO_TRANSITIONS,
    "component_classes": ("slow",) * 2 + ("medium",) * 2 + ("fast",),
    "expected_num_machines": 5,
    "degradation_model": _GAMMA_V3_HETERO_DEGRADATION,
}
ENV_SPECS["gamma_v3_hetero_cs5n_m10"] = {
    **ENV_SPECS["gamma_v3_cs50"],
    "transition_no_maintenance_by_class": _GAMMA_V3_HETERO_TRANSITIONS,
    "component_classes": ("slow",) * 4 + ("medium",) * 3 + ("fast",) * 3,
    "expected_num_machines": 10,
    "degradation_model": _GAMMA_V3_HETERO_DEGRADATION,
}
ENV_SPECS["gamma_v3_hetero_cs5n_m40"] = {
    **ENV_SPECS["gamma_v3_cs200"],
    "transition_no_maintenance_by_class": _GAMMA_V3_HETERO_TRANSITIONS,
    "component_classes": ("slow",) * 14 + ("medium",) * 14 + ("fast",) * 12,
    "expected_num_machines": 40,
    "degradation_model": _GAMMA_V3_HETERO_DEGRADATION,
}

ENV_SPECS["gamma_v3_hetero_cs25n_m5"] = {
    **ENV_SPECS["gamma_v3_cs125"],
    "transition_no_maintenance_by_class": _GAMMA_V3_HETERO_TRANSITIONS,
    "component_classes": ("slow",) * 2 + ("medium",) * 2 + ("fast",),
    "expected_num_machines": 5,
    "degradation_model": _GAMMA_V3_HETERO_DEGRADATION,
}
ENV_SPECS["gamma_v3_hetero_cs25n_m10"] = {
    **ENV_SPECS["gamma_v3_cs250"],
    "transition_no_maintenance_by_class": _GAMMA_V3_HETERO_TRANSITIONS,
    "component_classes": ("slow",) * 4 + ("medium",) * 3 + ("fast",) * 3,
    "expected_num_machines": 10,
    "degradation_model": _GAMMA_V3_HETERO_DEGRADATION,
}
ENV_SPECS["gamma_v3_hetero_cs25n_m20"] = {
    **ENV_SPECS["gamma_v3_cs500"],
    "transition_no_maintenance_by_class": _GAMMA_V3_HETERO_TRANSITIONS,
    "component_classes": ("slow",) * 7 + ("medium",) * 7 + ("fast",) * 6,
    "expected_num_machines": 20,
    "degradation_model": _GAMMA_V3_HETERO_DEGRADATION,
}

ENV_SPECS["gamma_v3_hetero_cs25n_m40"] = {
    **ENV_SPECS["gamma_v3_cs1000"],
    "transition_no_maintenance_by_class": _GAMMA_V3_HETERO_TRANSITIONS,
    "component_classes": ("slow",) * 14 + ("medium",) * 14 + ("fast",) * 12,
    "expected_num_machines": 40,
    "degradation_model": _GAMMA_V3_HETERO_DEGRADATION,
}

_BURNIN_DISTRIBUTION_CACHE: Dict[Tuple[object, ...], np.ndarray] = {}
_COMPONENT_TRANSITION_CACHE: Dict[Tuple[str, int], np.ndarray] = {}


def get_env_spec(env_name: str = DEFAULT_ENV_NAME) -> Dict[str, object]:
    if env_name not in ENV_SPECS:
        raise ValueError(f"Unknown env_name='{env_name}'. Available: {sorted(ENV_SPECS)}")
    return ENV_SPECS[env_name]


def serializable_environment_spec(env_name: str) -> Dict[str, object]:
    """Return the gamma-v3 settings recorded alongside a generated dataset."""
    spec = get_env_spec(env_name)
    metadata = {
        "env_name": env_name,
        "failed_state": int(spec["failed_state"]),
        "transition_no_maintenance": np.asarray(
            spec["transition_no_maintenance"], dtype=np.float64
        ).tolist(),
        "preventive_cost_mode": str(spec["cpm_mode"]),
        "corrective_cost": float(spec["ccm"]),
        "setup_cost": float(spec["cs"]),
        "operating_cost_intercept": float(spec["operating_reward_intercept"]),
        "operating_cost_slope": float(spec["operating_reward_slope"]),
        "operating_cost_action0_only": bool(spec["operating_cost_action0_only"]),
        "initialization_mode": str(spec["initialization_mode"]),
        "initialization_thresholds": list(spec["initialization_thresholds"]),
        "initialization_burnin_steps": int(spec["initialization_burnin_steps"]),
        "degradation_model": dict(spec["degradation_model"]),
        "preventive_cost_constant": float(spec["cpm_constant"]),
    }
    if "transition_no_maintenance_by_class" in spec:
        metadata["component_classes"] = list(spec["component_classes"])
        metadata["transition_no_maintenance_by_class"] = {
            label: np.asarray(matrix, dtype=np.float64).tolist()
            for label, matrix in spec["transition_no_maintenance_by_class"].items()
        }
    return metadata


def get_state_values(env_name: str = DEFAULT_ENV_NAME) -> np.ndarray:
    return np.array(get_env_spec(env_name)["state_values"], copy=True)


def component_transition_matrices(
    num_machines: int,
    env_name: str = DEFAULT_ENV_NAME,
) -> Optional[np.ndarray]:
    spec = get_env_spec(env_name)
    transitions = spec.get("transition_no_maintenance_by_class")
    classes = spec.get("component_classes")
    if transitions is None and classes is None:
        return None
    if transitions is None or classes is None:
        raise ValueError("Heterogeneous environments require transitions and classes.")
    if len(classes) != num_machines:
        raise ValueError(
            f"Environment '{env_name}' requires {len(classes)} machines, "
            f"not {num_machines}."
        )
    cache_key = (env_name, num_machines)
    cached = _COMPONENT_TRANSITION_CACHE.get(cache_key)
    if cached is not None:
        return cached
    stacked = np.stack(
        [np.asarray(transitions[label], dtype=np.float64) for label in classes],
        axis=0,
    )
    stacked.setflags(write=False)
    _COMPONENT_TRANSITION_CACHE[cache_key] = stacked
    return stacked


def observation_dim(num_machines: int, env_name: str = DEFAULT_ENV_NAME) -> int:
    get_env_spec(env_name)
    return int(num_machines)


def split_observation(
    observation: Sequence[int],
    num_machines: Optional[int] = None,
    env_name: str = DEFAULT_ENV_NAME,
) -> Tuple[np.ndarray, None]:
    get_env_spec(env_name)
    states = np.asarray(observation, dtype=np.int32).reshape(-1)
    return states[:num_machines].astype(np.int32), None


def sample_initial_observation(
    num_machines: int,
    rng: Optional[np.random.RandomState] = None,
    env_name: str = DEFAULT_ENV_NAME,
) -> np.ndarray:
    spec = get_env_spec(env_name)
    rng = np.random if rng is None else rng
    threshold = int(rng.choice(np.asarray(spec["initialization_thresholds"], dtype=np.int32)))
    burnin_steps = int(spec["initialization_burnin_steps"])
    component_transitions = component_transition_matrices(num_machines, env_name=env_name)
    if component_transitions is None:
        component_transitions = np.repeat(
            np.asarray(spec["transition_no_maintenance"], dtype=np.float64)[np.newaxis, :, :],
            num_machines,
            axis=0,
        )
        component_classes = ("homogeneous",) * num_machines
    else:
        component_classes = tuple(spec["component_classes"])

    component_states = np.empty(num_machines, dtype=np.int32)
    state_values = get_state_values(env_name)
    for class_label in dict.fromkeys(component_classes):
        class_indices = np.flatnonzero(
            np.asarray(component_classes, dtype=object) == class_label
        )
        transition = component_transitions[class_indices[0]]
        cache_key = (env_name, class_label, threshold, burnin_steps)
        distribution = _BURNIN_DISTRIBUTION_CACHE.get(cache_key)
        if distribution is None:
            policy_transition = transition.copy()
            reset_row = np.zeros(transition.shape[1], dtype=np.float64)
            reset_row[0] = 1.0
            policy_transition[threshold:] = reset_row
            distribution = np.zeros(transition.shape[0], dtype=np.float64)
            distribution[0] = 1.0
            for _ in range(burnin_steps):
                distribution = distribution @ policy_transition
            distribution /= distribution.sum()
            _BURNIN_DISTRIBUTION_CACHE[cache_key] = distribution
        component_states[class_indices] = rng.choice(
            state_values, size=class_indices.size, p=distribution
        ).astype(np.int32)
    return component_states


def cost_function(states: Sequence[int], actions: Sequence[int], env_name: str = DEFAULT_ENV_NAME) -> float:
    spec = get_env_spec(env_name)
    failed_state = int(spec["failed_state"])
    ccm = float(spec["ccm"])
    component_states, _ = split_observation(states, env_name=env_name)
    actions_arr = np.asarray(actions, dtype=np.int32)
    cpm = np.full(component_states.shape, float(spec["cpm_constant"]), dtype=np.float32)
    y = (actions_arr == 1) & (component_states != failed_state)
    z = (actions_arr == 1) & (component_states == failed_state)
    intercept = float(spec["operating_reward_intercept"])
    slope = float(spec["operating_reward_slope"])
    running_costs = intercept + slope * component_states.astype(np.float32)
    operating_cost = float(np.sum(running_costs[actions_arr == 0]))
    cost = operating_cost + np.sum(cpm * y + ccm * z)
    if np.any(actions_arr):
        cost += float(spec["cs"])
    return float(cost)





def take_step(
    states: Sequence[int],
    actions: Sequence[int],
    rng: Optional[np.random.RandomState] = None,
    env_name: str = DEFAULT_ENV_NAME,
) -> Tuple[np.ndarray, float]:
    spec = get_env_spec(env_name)
    rng = np.random if rng is None else rng
    component_states, _ = split_observation(states, env_name=env_name)
    actions_arr = project_action(states, actions, env_name=env_name)
    component_transitions = component_transition_matrices(
        component_states.shape[0], env_name=env_name
    )
    if component_transitions is None:
        transitions = np.asarray(spec["transition_no_maintenance"], dtype=np.float64)
        transition_rows = transitions[component_states]
    else:
        transition_rows = component_transitions[
            np.arange(component_states.shape[0]), component_states
        ]

    # Draw once for every component, including maintained components, to
    # preserve the episode's random-number sequence.
    state_cdf = np.cumsum(transition_rows, axis=1)
    state_cdf[:, -1] = 1.0
    uniforms = rng.random_sample(component_states.shape[0])
    next_without_maintenance = np.sum(
        uniforms[:, np.newaxis] > state_cdf, axis=1
    ).astype(np.int32)
    next_states = np.where(actions_arr == 1, 0, next_without_maintenance).astype(np.int32)
    return next_states, cost_function(states, actions_arr, env_name=env_name)


def random_viable_action(
    states: Sequence[int],
    rng: Optional[np.random.RandomState] = None,
    env_name: str = DEFAULT_ENV_NAME,
) -> np.ndarray:
    spec = get_env_spec(env_name)
    rng = np.random if rng is None else rng
    failed_state = int(spec["failed_state"])
    enforce_zero = bool(spec["enforce_zero_no_maintenance"])
    actions: List[int] = []
    component_states, _ = split_observation(states, env_name=env_name)
    for state in component_states:
        if state == failed_state:
            actions.append(1)
        elif enforce_zero and state == 0:
            actions.append(0)
        else:
            actions.append(int(rng.choice([0, 1])))
    return np.asarray(actions, dtype=np.int32)


def threshold_policy(
    states: Sequence[int],
    threshold: Optional[int] = None,
    env_name: str = DEFAULT_ENV_NAME,
) -> np.ndarray:
    spec = get_env_spec(env_name)
    threshold_value = int(spec["threshold"] if threshold is None else threshold)
    component_states, _ = split_observation(states, env_name=env_name)
    actions = np.asarray(
        [1 if int(state) >= threshold_value else 0 for state in component_states],
        dtype=np.int32,
    )
    return project_action(states, actions, env_name=env_name)


def opportunity_threshold_policy(
    states: Sequence[int],
    trigger: Optional[int] = None,
    opportunity_threshold: Optional[int] = None,
    env_name: str = DEFAULT_ENV_NAME,
) -> np.ndarray:
    spec = get_env_spec(env_name)
    trigger_value = int(
        spec.get("opportunity_trigger", spec["threshold"])
        if trigger is None else trigger
    )
    opportunity_value = int(
        spec.get("opportunity_threshold", trigger_value)
        if opportunity_threshold is None else opportunity_threshold
    )
    if opportunity_value > trigger_value:
        raise ValueError("opportunity_threshold must not exceed trigger")
    component_states, _ = split_observation(states, env_name=env_name)
    has_trigger = bool(np.any(component_states >= trigger_value))
    actions = (
        (component_states >= opportunity_value).astype(np.int32)
        if has_trigger else np.zeros(component_states.shape[0], dtype=np.int32)
    )
    return project_action(states, actions, env_name=env_name)


def project_action(
    states: Sequence[int],
    actions: Sequence[int],
    env_name: str = DEFAULT_ENV_NAME,
) -> np.ndarray:
    spec = get_env_spec(env_name)
    failed_state = int(spec["failed_state"])
    enforce_zero = bool(spec["enforce_zero_no_maintenance"])
    component_states, _ = split_observation(states, env_name=env_name)
    actions_arr = np.asarray(actions, dtype=np.int32).reshape(-1)
    if actions_arr.shape[0] != component_states.shape[0]:
        actions_arr = actions_arr[:component_states.shape[0]]
    corrected_arr = np.clip(actions_arr, 0, 1).astype(np.int32)
    corrected_arr[component_states == failed_state] = 1
    if enforce_zero:
        corrected_arr[component_states == 0] = 0

    return corrected_arr


class MachineMaintenanceEnv(gym.Env):
    metadata = {"render.modes": []}

    def __init__(
        self,
        num_machines: int = 25,
        horizon: int = 100,
        reward_is_negative_cost: bool = True,
        seed: Optional[int] = None,
        env_name: str = DEFAULT_ENV_NAME,
    ):
        super().__init__()
        self.num_machines = num_machines
        self.horizon = horizon
        self.reward_is_negative_cost = reward_is_negative_cost
        self.env_name = env_name
        self.spec = get_env_spec(env_name)
        component_transition_matrices(num_machines, env_name=env_name)
        self.state_values = np.asarray(self.spec["state_values"], dtype=np.int32)

        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=float(self.state_values.max()),
            shape=(observation_dim(num_machines, env_name=env_name),),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.MultiBinary(num_machines)

        self._rng = np.random.RandomState(seed)
        self._state = None
        self._t = 0
        self._episode_return = 0.0
        self._episode_cost = 0.0

    def seed(self, seed: Optional[int] = None):
        self._rng = np.random.RandomState(seed)
        return [seed]

    def reset(self):
        self._t = 0
        self._episode_return = 0.0
        self._episode_cost = 0.0
        self._state = sample_initial_observation(
            self.num_machines, rng=self._rng, env_name=self.env_name
        )
        return self._state.astype(np.float32)

    def step(self, action):
        if self._state is None:
            raise ValueError("Environment must be reset before calling step().")

        action_arr = np.asarray(action, dtype=np.int32).reshape(self.num_machines)
        action_arr = project_action(self._state, action_arr, env_name=self.env_name)

        next_state, cost = take_step(self._state, action_arr, rng=self._rng, env_name=self.env_name)
        reward = -cost if self.reward_is_negative_cost else cost

        self._state = next_state
        self._t += 1
        self._episode_return += reward
        self._episode_cost += cost

        done = self._t >= self.horizon
        info: Dict[str, Dict[str, float]] = {}
        if done:
            info["episode"] = {
                "return": self._episode_return,
                "length": self._t,
                "cost": self._episode_cost,
            }

        return self._state.astype(np.float32), float(reward), done, info
