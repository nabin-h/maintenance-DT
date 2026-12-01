"""Finite-horizon setup-cost lower bounds for the eight gamma-v3 environments."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT_SOURCE = ROOT / "src" / "maintenance_dt" / "environment.py"
from maintenance_dt.environment import get_env_spec  # noqa: E402


HORIZON = 100
DISCOUNT = 0.95
SIZES = (20, 40)
SETUP_RATES = (5, 25)
SYSTEM_TYPES = ("homogeneous", "heterogeneous")


def environment_name(system_type: str, machines: int, setup_rate: int) -> str:
    if system_type == "homogeneous":
        return f"gamma_v3_cs{machines * setup_rate}"
    return f"gamma_v3_hetero_cs{setup_rate}n_m{machines}"


def burnin_marginal(transition: np.ndarray, spec: dict) -> np.ndarray:
    thresholds = tuple(int(x) for x in spec["initialization_thresholds"])
    steps = int(spec["initialization_burnin_steps"])
    marginals = []
    for threshold in thresholds:
        policy_transition = transition.copy()
        policy_transition[threshold:] = 0.0
        policy_transition[threshold:, 0] = 1.0
        distribution = np.zeros(transition.shape[0], dtype=np.float64)
        distribution[0] = 1.0
        for _ in range(steps):
            distribution = distribution @ policy_transition
        marginals.append(distribution / distribution.sum())
    return np.mean(marginals, axis=0)


def component_values(
    transition: np.ndarray, spec: dict, charge: float,
    horizon: int = HORIZON, discount: float = DISCOUNT,
) -> np.ndarray:
    states = transition.shape[0]
    failed = int(spec["failed_state"])
    assert states == 10 and failed == 9
    assert spec["cpm_mode"] == "constant"
    assert spec["operating_cost_action0_only"]
    values = np.zeros((horizon + 1, states), dtype=np.float64)
    maintenance_cost = np.full(states, float(spec["cpm_constant"]) + charge)
    maintenance_cost[failed] = float(spec["ccm"]) + charge
    for t in range(horizon - 1, -1, -1):
        no_maintenance = (
            float(spec["operating_reward_slope"]) * np.arange(states)
            + discount * transition @ values[t + 1]
        )
        maintain = maintenance_cost + discount * values[t + 1, 0]
        values[t] = np.minimum(no_maintenance, maintain)
        values[t, 0] = no_maintenance[0]
        values[t, failed] = maintain[failed]
    return values


def compute_one(system_type: str, machines: int, setup_rate: int) -> dict:
    name = environment_name(system_type, machines, setup_rate)
    spec = get_env_spec(name)
    setup_cost = float(spec["cs"])
    assert setup_cost == machines * setup_rate
    assert spec["initialization_mode"] == "threshold_burnin"
    assert spec["operating_reward_intercept"] == 0.0
    assert "capacity_normal" not in spec and "include_window_phase" not in spec
    if system_type == "homogeneous":
        classes = {"homogeneous": machines}
        transitions = {"homogeneous": np.asarray(spec["transition_no_maintenance"], dtype=np.float64)}
    else:
        labels = tuple(spec["component_classes"])
        assert len(labels) == machines
        classes = {label: labels.count(label) for label in dict.fromkeys(labels)}
        transitions = {
            label: np.asarray(spec["transition_no_maintenance_by_class"][label], dtype=np.float64)
            for label in classes
        }

    charge = setup_cost / machines
    class_results = {}
    lower_bound = 0.0
    for label, count in classes.items():
        transition = transitions[label]
        assert np.allclose(transition.sum(axis=1), 1.0, atol=1e-12)
        marginal = burnin_marginal(transition, spec)
        assert np.isclose(marginal.sum(), 1.0, atol=1e-12)
        values = component_values(transition, spec, charge)
        initial_value = float(marginal @ values[0])
        lower_bound += count * initial_value
        class_results[label] = {
            "machines": count,
            "initial_marginal": marginal.tolist(),
            "single_component_value": initial_value,
        }

    # For any binary action, (Cs/N) times the batch size is at most Cs.
    assert all(charge * k <= setup_cost + 1e-10 for k in range(machines + 1))
    return {
        "system_type": system_type,
        "environment": name,
        "machines": machines,
        "setup_cost": setup_cost,
        "setup_cost_per_machine": charge,
        "lower_bound": lower_bound,
        "classes": class_results,
    }


def main() -> None:
    results = [
        compute_one(system_type, machines, setup_rate)
        for system_type in SYSTEM_TYPES
        for machines in SIZES
        for setup_rate in SETUP_RATES
    ]
    payload = {
        "method": "equal_allocation_lagrangian_setup_cost_lower_bound",
        "horizon": HORIZON,
        "discount": DISCOUNT,
        "environment_source": str(ENVIRONMENT_SOURCE),
        "environment_source_sha256": hashlib.sha256(ENVIRONMENT_SOURCE.read_bytes()).hexdigest(),
        "initialization": "exact marginal from an equal mixture of thresholds 5, 6, 7 after 500 burn-in steps",
        "results": results,
    }
    output = Path(__file__).with_name("bounds.json")
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for row in results:
        print(f"{row['system_type']:13} M{row['machines']:2} Cs={row['setup_cost']:4.0f} "
              f"LB={row['lower_bound']:.2f}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
