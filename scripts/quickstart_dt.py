"""Generate small inputs and exercise DT training, selection, and evaluation on CPU."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "outputs" / "dt-quickstart"
    output.mkdir(parents=True, exist_ok=True)
    demo_root = output / "inputs"
    sys.path.insert(0, str(ROOT))
    from scripts import run_dt_gamma_v3_threshold_only as dataset

    dataset.ENV_NAME = "gamma_v3_cs25"
    dataset.GROUPING_REFERENCES = ((8, 5),)
    from argparse import Namespace

    config_path, _ = dataset.prepare(
        Namespace(
            num_machines=5, num_episodes=20, horizon=8, discount=0.95,
            dataset_seed=42, max_steps=2, eval_interval=1, eval_episodes=2,
            learning_rate=1e-4, warmup_steps=1, device="cpu",
        ),
        demo_root,
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(
        batch_size=4, n_embd=16, n_head=2, n_block=1, context_len=4,
        eval_iters=1, log_interval=1, lr_schedule="warmup_constant",
    )
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "run_dt_multiseed_pipeline.py"),
            "--config", str(config_path), "--output_root", str(output),
            "--seeds", "123", "--selection_start_step", "1",
            "--reeval_episodes", "2", "--reeval_seed", "60000",
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
