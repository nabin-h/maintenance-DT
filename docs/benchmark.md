# Benchmark settings

| System | Setup cost per component | Homogeneous environment | Heterogeneous environment |
| --- | ---: | --- | --- |
| M20 | 5 | `gamma_v3_cs100` | `gamma_v3_hetero_cs5n_m20` |
| M20 | 25 | `gamma_v3_cs500` | `gamma_v3_hetero_cs25n_m20` |
| M40 | 5 | `gamma_v3_cs200` | `gamma_v3_hetero_cs5n_m40` |
| M40 | 25 | `gamma_v3_cs1000` | `gamma_v3_hetero_cs25n_m40` |

Use `--dataset-family plausible_mix` for threshold-and-opportunistic (TO) data and `--dataset-family threshold_only` for threshold-only (TH) data. Both use 20,000 trajectories of 100 steps, discount 0.95, and dataset seed 42.

Costs, degradation matrices, and initialization are defined in [environment.py](../src/maintenance_dt/environment.py). The JSON files under `configs/` select the [DT](../scripts/run_dt_gamma_v3_eight_setup_batch.py), [IQL](../baselines/iql/run_iql_gamma_v3_multiseed_suite.py), [TD3+BC](../baselines/td3bc/scripts/run_gamma_v3_td3bc_full_benchmark.py), and [BPPO](../baselines/bppo/scripts/run_gamma_v3_bppo_faithful_full.py) runners. Appendix C of the paper lists the method settings.

The reported homogeneous M40 TO DT run at setup cost 1000 used staged training. The fresh single-case command uses the standard DT schedule instead. The ten-state M5/M10 examples are separate from the paper's four-state M5 sensitivity study.

To run the full comparison, omit `--environment` and `--seed` from the benchmark commands. Add `--dry-run` to preview the launch commands.

## Information-relaxation bound

```sh
python -m pip install -e ".[bounds]"
python -m lagrangian_bound.gamma_v3.compute_information_bounds --components 20,40 --binary_setup
```

The calculation uses 60 sampled paths per environment. Solver versions and time limits can affect the results.
