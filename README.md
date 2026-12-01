# Maintenance Decision Transformer

Code for *Multi-Component Condition-Based Maintenance using Transformer-Based Offline Reinforcement Learning Approach*. This repository provides the ten-state maintenance benchmark for DT, IQL, TD3+BC, and BPPO.

## Install and try DT

Use Python 3.11. Run commands from the repository root.

```sh
python -m pip install -e .
python scripts/quickstart_dt.py
```

The quick start trains for two updates on CPU and writes results to `outputs/dt-quickstart/`. It does not reproduce a paper result.

## Run one benchmark case

These commands use homogeneous M20, setup cost 100, threshold-only data, and seed 123. For IQL or BPPO, install the corresponding extra: `python -m pip install -e ".[iql]"` or `python -m pip install -e ".[bppo]"`. The DT, TD3+BC, and BPPO benchmark runs require a CUDA build of PyTorch 2.5.1.

```sh
python scripts/prepare_datasets.py --environment gamma_v3_cs100 --dataset-family threshold_only
python scripts/run_benchmark.py dt --environment gamma_v3_cs100 --dataset-family threshold_only --seed 123
python scripts/run_benchmark.py iql --environment gamma_v3_cs100 --dataset-family threshold_only --seed 123
python scripts/run_benchmark.py td3bc --environment gamma_v3_cs100 --dataset-family threshold_only --seed 123
python scripts/run_benchmark.py bppo --environment gamma_v3_cs100 --dataset-family threshold_only --seed 123
```

Run only the method you want to test. See [benchmark settings](docs/benchmark.md) for other cases and the lower-bound calculation. Table I in the paper reports the benchmark results.

For citation details, see [CITATION.cff](CITATION.cff). Baseline license notices are in their respective directories.
