"""Stratified information-relaxation bounds for the executable gamma-v3 model.

Binary setup decisions retain the actual fixed charge. Component flows can stay
continuous: fixing the setup schedule leaves independent integral network flows.
The relaxed-setup LP and MIP dual bounds remain lower bounds at solver timeouts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lagrangian_bound.gamma_v3.compute_bounds import (  # noqa: E402
    DISCOUNT, ENVIRONMENT_SOURCE, HORIZON, component_values, environment_name, get_env_spec,
)
from maintenance_dt.environment import component_transition_matrices  # noqa: E402

STATES = 10
PAIRS = tuple((s, a) for s in range(STATES) for a in (0, 1)
              if not (s == 0 and a == 1) and not (s == 9 and a == 0))
PAIR_STATES = np.array([s for s, _ in PAIRS])
PAIR_ACTIONS = np.array([a for _, a in PAIRS])
SOURCE_HASH = hashlib.sha256(ENVIRONMENT_SOURCE.read_bytes()).hexdigest()


@dataclass
class Model:
    name: str
    system_type: str
    machines: int
    horizon: int
    discount: float
    setup: float
    transitions: np.ndarray
    pair_transitions: np.ndarray
    pair_costs: np.ndarray
    values: np.ndarray
    initial_by_threshold: dict[int, np.ndarray]
    lower_bound: float


def make_model(system_type: str, machines: int, setup_rate: int,
               horizon: int = HORIZON, discount: float = DISCOUNT) -> Model:
    name = environment_name(system_type, machines, setup_rate)
    spec = get_env_spec(name)
    assert spec["failed_state"] == 9 and spec["enforce_zero_no_maintenance"]
    assert spec["cpm_mode"] == "constant" and spec["operating_cost_action0_only"]
    assert spec["operating_reward_intercept"] == 0
    assert spec["initialization_mode"] == "threshold_burnin"
    assert "capacity_normal" not in spec and "include_window_phase" not in spec
    transitions = component_transition_matrices(machines, env_name=name)
    if transitions is None:
        transitions = np.repeat(np.asarray(spec["transition_no_maintenance"])[None], machines, axis=0)
    transitions = np.asarray(transitions, dtype=np.float64)
    assert transitions.shape == (machines, STATES, STATES)
    assert np.allclose(transitions.sum(axis=2), 1, atol=1e-12)
    pair_transitions = transitions[:, PAIR_STATES].copy()
    pair_transitions[:, PAIR_ACTIONS == 1] = 0
    pair_transitions[:, PAIR_ACTIONS == 1, 0] = 1
    costs = np.where(PAIR_ACTIONS == 0,
                     float(spec["operating_reward_slope"]) * PAIR_STATES,
                     np.where(PAIR_STATES == 9, float(spec["ccm"]), float(spec["cpm_constant"])))
    values = np.stack([component_values(p, spec, float(spec["cs"]) / machines,
                                      horizon, discount) for p in transitions])
    distributions = {}
    for threshold in spec["initialization_thresholds"]:
        p = transitions.copy()
        p[:, threshold:] = 0
        p[:, threshold:, 0] = 1
        mu = np.zeros((machines, STATES))
        mu[:, 0] = 1
        for _ in range(spec["initialization_burnin_steps"]):
            mu = np.einsum("is,isj->ij", mu, p)
        distributions[int(threshold)] = mu / mu.sum(axis=1, keepdims=True)
    marginal = np.mean(list(distributions.values()), axis=0)
    lower_bound = float(np.sum(marginal * values[:, 0]))
    return Model(name, system_type, machines, horizon, discount, float(spec["cs"]),
                 transitions, pair_transitions, costs, values, distributions, lower_bound)


def draw_path(model: Model, seed: int, sample: int) -> tuple[int, np.ndarray, np.ndarray]:
    thresholds = tuple(model.initial_by_threshold)
    threshold = thresholds[sample % len(thresholds)]
    rng = np.random.default_rng(np.random.SeedSequence(
        [seed, model.machines, int(model.system_type == "heterogeneous"), sample]))
    # The environment draws ONE threshold for the whole system, then components
    # independently conditional on that threshold. Mixing each marginal first
    # would incorrectly remove the initial cross-component dependence.
    mu = model.initial_by_threshold[threshold]
    initial = np.array([rng.choice(STATES, p=p) for p in mu], dtype=np.int32)
    return threshold, initial, rng.random((model.machines, model.horizon))


def build_pathwise_problem(model: Model, initial: np.ndarray, uniforms: np.ndarray):
    n, horizon, pairs = model.machines, model.horizon, len(PAIRS)
    assert uniforms.shape == (n, horizon) and initial.shape == (n,)
    cumulative = np.cumsum(model.pair_transitions, axis=2)
    cumulative[:, :, -1] = 1.0
    next_states = np.sum(uniforms[:, :, None, None] > cumulative[:, None], axis=3)
    next_values = model.values[:, 1:]
    expected = np.einsum("ips,its->itp", model.pair_transitions, next_values)
    realized = np.take_along_axis(next_values, next_states, axis=2)
    discounts = model.discount ** np.arange(horizon)
    costs = discounts[None, :, None] * (
        model.pair_costs[None, None, :] + model.discount * (expected - realized))
    flow_count = n * horizon * pairs
    objective = np.r_[costs.ravel(), model.setup * discounts]
    columns = np.arange(flow_count).reshape(n, horizon, pairs)
    block = (np.arange(n)[:, None] * horizon + np.arange(horizon)[None, :]) * STATES
    outgoing_rows = block[:, :, None] + PAIR_STATES
    incoming_rows = block[:, 1:, None] + next_states[:, :-1]
    conservation_count = n * horizon * STATES
    link_rows = conservation_count + np.arange(n * horizon).reshape(n, horizon)
    maintenance = PAIR_ACTIONS == 1
    rows = np.r_[outgoing_rows.ravel(), incoming_rows.ravel(),
                 np.broadcast_to(link_rows[:, :, None], (n, horizon, maintenance.sum())).ravel(),
                 link_rows.ravel()]
    cols = np.r_[columns.ravel(), columns[:, :-1].ravel(), columns[:, :, maintenance].ravel(),
                 np.broadcast_to(flow_count + np.arange(horizon), (n, horizon)).ravel()]
    coefficients = np.r_[np.ones(flow_count), -np.ones(n * (horizon - 1) * pairs),
                          np.ones(n * horizon * maintenance.sum()), -np.ones(n * horizon)]
    matrix = coo_matrix((coefficients, (rows, cols)),
                        shape=(conservation_count + n * horizon, flow_count + horizon)).tocsc()
    rhs = np.zeros(conservation_count)
    rhs[np.arange(n) * horizon * STATES + initial] = 1
    constraints = LinearConstraint(matrix, np.r_[rhs, np.full(n * horizon, -np.inf)],
                                   np.r_[rhs, np.zeros(n * horizon)])
    # Remove arcs unreachable under the sampled noise, without changing the
    # anticipative problem. This is particularly helpful for slow degradation.
    reachable = np.zeros((n, STATES), dtype=bool)
    reachable[np.arange(n), initial] = True
    upper = np.ones(flow_count + horizon)
    for t in range(horizon):
        active = reachable[:, PAIR_STATES]
        upper[columns[:, t].ravel()] = active.ravel()
        reachable = np.zeros_like(reachable)
        component, pair = np.nonzero(active)
        reachable[component, next_states[component, t, pair]] = True
    return objective, Bounds(np.zeros_like(upper), upper), constraints, flow_count


def solver_bound(result, binary: bool, fallback: float) -> float:
    # A MIP incumbent is an UPPER bound on the pathwise minimum, even when the
    # solver reports success within a relative gap tolerance. Use its dual bound.
    candidate = getattr(result, "mip_dual_bound", None) if binary else (
        result.fun if result.success else None)
    if candidate is not None and np.isfinite(candidate):
        return max(fallback, float(candidate))
    return fallback


def solve_path(model: Model, sample: int, seed: int, binary: bool,
               time_limit: float, mip_gap: float) -> dict:
    threshold, initial, uniforms = draw_path(model, seed, sample)
    started = time.perf_counter()
    objective, bounds, constraints, flow_count = build_pathwise_problem(model, initial, uniforms)
    baseline = float(model.values[np.arange(model.machines), 0, initial].sum())
    lp_start = time.perf_counter()
    lp = milp(objective, integrality=np.zeros(objective.size), bounds=bounds,
              constraints=constraints, options={"presolve": True, "time_limit": time_limit})
    lp_seconds = time.perf_counter() - lp_start
    lp_bound = solver_bound(lp, False, baseline)
    record = dict(sample=sample, initialization_threshold=threshold, initial_states=initial.tolist(),
                  scalar_initial_value=baseline, lp_bound=lp_bound, lp_gain=lp_bound-baseline,
                  lp_status=int(lp.status), lp_seconds=lp_seconds,
                  binary_bound=None, binary_gain=None, binary_incumbent=None,
                  binary_dual_bound=None, binary_status=None, binary_mip_gap=None,
                  binary_seconds=0.0, binary_certificate=None)
    integral_lp = (lp.success and lp.x is not None and
                   np.max(np.abs(lp.x[flow_count:] - np.rint(lp.x[flow_count:]))) < 1e-9)
    if binary and integral_lp:
        record.update(binary_bound=lp_bound, binary_gain=lp_bound-baseline,
                      binary_incumbent=float(lp.fun), binary_dual_bound=float(lp.fun),
                      binary_status=0, binary_mip_gap=0.0,
                      binary_certificate="LP optimum has integral setup variables")
    elif binary:
        integrality = np.zeros(objective.size)
        integrality[flow_count:] = 1
        mip_start = time.perf_counter()
        mip = milp(objective, integrality=integrality, bounds=bounds, constraints=constraints,
                   options={"presolve": True, "time_limit": time_limit, "mip_rel_gap": mip_gap})
        bound = solver_bound(mip, True, lp_bound)
        incumbent = float(mip.fun) if mip.fun is not None and np.isfinite(mip.fun) else None
        dual = getattr(mip, "mip_dual_bound", None)
        gap = getattr(mip, "mip_gap", None)
        record.update(binary_bound=bound, binary_gain=bound-baseline, binary_incumbent=incumbent,
                      binary_dual_bound=float(dual) if dual is not None and np.isfinite(dual) else None,
                      binary_status=int(mip.status),
                      binary_mip_gap=float(gap) if gap is not None and np.isfinite(gap) else None,
                      binary_seconds=time.perf_counter()-mip_start,
                      binary_certificate="MIP dual bound (with LP/scalar fallback)")
        if incumbent is not None and bound > incumbent + 1e-5:
            raise AssertionError("Certified path bound exceeds the feasible path incumbent")
    record["total_seconds"] = time.perf_counter() - started
    return record


def summarize(paths: list[dict], model: Model, kind: str, confidence: float) -> dict:
    strata = []
    for threshold in model.initial_by_threshold:
        gains = np.array([p[f"{kind}_gain"] for p in paths
                          if p["initialization_threshold"] == threshold], dtype=float)
        if gains.size < 2:
            return {"samples": len(paths), "status": "at least two paths per stratum required"}
        strata.append(dict(threshold=threshold, samples=int(gains.size), mean_gain=float(gains.mean()),
                           variance=float(gains.var(ddof=1))))
    weight = 1.0 / len(strata)
    terms = [weight**2 * s["variance"] / s["samples"] for s in strata]
    variance = sum(terms)
    denominator = sum(x*x / (s["samples"]-1) for x, s in zip(terms, strata))
    df = variance*variance / denominator if denominator else math.inf
    se = math.sqrt(variance)
    mean = model.lower_bound + weight * sum(s["mean_gain"] for s in strata)
    lower = mean - float(student_t.ppf(confidence, df)) * se if se else mean
    return dict(samples=len(paths), estimated_mean=mean, standard_error=se,
                approximate_one_sided_lower_limit=lower,
                reported_lower_reference=max(model.lower_bound, lower),
                confidence_level=confidence, degrees_of_freedom=df if math.isfinite(df) else None,
                raw_pathwise_mean=float(np.mean([p[f"{kind}_bound"] for p in paths])),
                deterministic_baseline=model.lower_bound, strata=strata,
                total_seconds=sum(p[f"{kind}_seconds"] for p in paths),
                solver_success_count=sum(p[f"{kind}_status"] == 0 for p in paths))


def run_case(model: Model, args) -> dict:
    output = args.output_dir / f"{model.name}_M{model.machines}.json"
    signature = dict(schema_version=1, environment=model.name, machines=model.machines,
                     horizon=model.horizon, discount=model.discount, seed=args.seed,
                     binary_setup=args.binary_setup, time_limit=args.time_limit,
                     mip_rel_gap=args.mip_rel_gap, confidence=args.confidence,
                     environment_source_sha256=SOURCE_HASH)
    paths = []
    if output.exists():
        previous = json.loads(output.read_text())
        if previous["configuration"] != signature:
            raise ValueError(f"Incompatible saved configuration: {output}; use another output directory")
        paths = previous["paths"]
    payload = dict(configuration=signature, deterministic_lower_bound=model.lower_bound,
                   setup_cost=model.setup,
                   estimator="Exact expected scalar value + stratified mean pathwise improvement",
                   confidence_interpretation="Approximate one-sided Student-t/Satterthwaite; pointwise, not simultaneous",
                   transitions=model.transitions.tolist(),
                   initial_by_threshold={str(k): v.tolist() for k, v in model.initial_by_threshold.items()},
                   paths=paths)
    for sample in range(len(paths), args.samples):
        record = solve_path(model, sample, args.seed, args.binary_setup, args.time_limit, args.mip_rel_gap)
        paths.append(record)
        payload["lp"] = summarize(paths, model, "lp", args.confidence)
        if args.binary_setup:
            payload["binary"] = summarize(paths, model, "binary", args.confidence)
        output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        binary_text = f" binary={record['binary_bound']:.2f} status={record['binary_status']}" if args.binary_setup else ""
        print(f"{model.name} M{model.machines} {sample+1}/{args.samples}: "
              f"LP={record['lp_bound']:.2f}{binary_text} {record['total_seconds']:.2f}s", flush=True)
    print(f"SAVED {output}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", default="10,20,40")
    parser.add_argument("--system_types", default="homogeneous,heterogeneous")
    parser.add_argument("--setup_rates", default="5,25")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--binary_setup", action="store_true")
    parser.add_argument("--time_limit", type=float, default=10.0)
    parser.add_argument("--mip_rel_gap", type=float, default=1e-8)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output_dir", type=Path, default=Path(__file__).with_name("information_results"))
    args = parser.parse_args()
    if args.samples < 6 or args.samples % 3:
        parser.error("Use at least six samples and a multiple of three for balanced strata")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for system_type in args.system_types.split(","):
        for machines in map(int, args.components.split(",")):
            for rate in map(int, args.setup_rates.split(",")):
                run_case(make_model(system_type, machines, rate), args)


if __name__ == "__main__":
    main()
