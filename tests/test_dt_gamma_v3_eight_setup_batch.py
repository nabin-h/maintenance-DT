from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_dt_gamma_v3_eight_setup_batch import (
    CHECKPOINT_EVAL_EPISODES,
    CONTEXT_LENGTH,
    EVAL_INTERVAL,
    LEARNING_RATE,
    LR_SCHEDULE,
    MAX_STEPS,
    REEVAL_SEED,
    SELECTION_END_STEP,
    SELECTION_START_STEP,
    SETUPS,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    apply_40k_protocol,
    family_tracking_path,
    freeze_setup_artifacts,
    prepare_command,
    refresh_seed_paths,
    relocate_family_results,
    seed_is_complete,
    seed_pipeline_command,
)


class EightSetupBatchTests(unittest.TestCase):
    def test_matrix_contains_exactly_eight_unique_environments(self) -> None:
        self.assertEqual(len(SETUPS), 8)
        self.assertEqual(len({setup.env_name for setup in SETUPS}), 8)
        self.assertEqual(
            {(setup.topology, setup.num_machines) for setup in SETUPS},
            {
                ("homogeneous", 20),
                ("homogeneous", 40),
                ("heterogeneous", 20),
                ("heterogeneous", 40),
            },
        )

    def test_fixed_protocol_replaces_old_cosine_defaults(self) -> None:
        config = apply_40k_protocol(
            {
                "max_steps": 10_000,
                "learning_rate": 3e-4,
                "weight_decay": 0.01,
                "lr_schedule": "warmup_cosine",
                "context_len": 100,
                "resume_step": 30_000,
            }
        )
        self.assertEqual(config["max_steps"], MAX_STEPS)
        self.assertEqual(config["eval_interval"], EVAL_INTERVAL)
        self.assertEqual(config["checkpoint_interval"], EVAL_INTERVAL)
        self.assertEqual(config["eval_episodes"], CHECKPOINT_EVAL_EPISODES)
        self.assertEqual(config["learning_rate"], LEARNING_RATE)
        self.assertEqual(config["weight_decay"], WEIGHT_DECAY)
        self.assertEqual(config["lr_schedule"], LR_SCHEDULE)
        self.assertEqual(config["warmup_steps"], WARMUP_STEPS)
        self.assertEqual(config["context_len"], CONTEXT_LENGTH)
        self.assertNotIn("resume_step", config)
        self.assertEqual(config["eval_steps"].split(",")[-1], str(MAX_STEPS))

    def test_prepare_and_training_commands_are_explicit(self) -> None:
        setup = SETUPS[0]
        prepare = prepare_command(setup, "plausible_mix", "python")
        self.assertIn("run_dt_gamma_v3_homogeneous_grouping.py", prepare[1])
        self.assertEqual(prepare[prepare.index("--max_steps") + 1], str(MAX_STEPS))
        self.assertIn("--prepare_only", prepare)

        command = seed_pipeline_command(
            Path("config.json"), Path("results"), 123, "python", False
        )
        self.assertEqual(command[command.index("--seeds") + 1], "123")
        self.assertEqual(
            command[command.index("--selection_start_step") + 1],
            str(SELECTION_START_STEP),
        )
        self.assertEqual(
            command[command.index("--selection_end_step") + 1],
            str(SELECTION_END_STEP),
        )
        self.assertEqual(
            command[command.index("--reeval_seed") + 1], str(REEVAL_SEED)
        )
        self.assertEqual(command[command.index("--max_parallel_seeds") + 1], "1")

    def test_setup_freezes_resolved_config_and_dataset_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset" / "trajectories.pkl"
            dataset.parent.mkdir()
            dataset.write_bytes(b"dataset-placeholder")
            metadata = {"dataset_seed": 42, "num_episodes": 20_000}
            (dataset.parent / "dataset_metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            config_path = root / "generated.json"
            config = {
                "dataset_path": str(dataset),
                "context_len": CONTEXT_LENGTH,
                "learning_rate": LEARNING_RATE,
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output_root = root / "results"

            frozen_path, config_hash = freeze_setup_artifacts(
                output_root,
                SETUPS[0],
                "threshold_only",
                config_path,
                {"git": {"commit": "test-commit"}},
            )

            self.assertEqual(json.loads(frozen_path.read_text()), config)
            self.assertEqual(len(config_hash), 64)
            self.assertEqual(
                json.loads(
                    (output_root / "dataset_metadata_snapshot.json").read_text()
                ),
                metadata,
            )
            manifest = json.loads((output_root / "run_manifest.json").read_text())
            self.assertEqual(manifest["resolved_training_config_sha256"], config_hash)

            config["context_len"] = 100
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Refusing to mix results"):
                freeze_setup_artifacts(
                    output_root,
                    SETUPS[0],
                    "threshold_only",
                    config_path,
                    {"git": {"commit": "test-commit"}},
                )

    def test_tracking_files_are_isolated_by_dataset_family(self) -> None:
        root = Path("results")
        plausible = family_tracking_path(
            root, "experiment_specification", "plausible_mix"
        )
        threshold = family_tracking_path(
            root, "experiment_specification", "threshold_only"
        )
        self.assertNotEqual(plausible, threshold)
        self.assertEqual(
            threshold.name, "experiment_specification_threshold_only.json"
        )

    def test_relocation_moves_only_the_requested_family_leaf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_base = root / "separate_threshold"
            destination_base = root / "shared"
            relative = SETUPS[0].relative_output_root("threshold_only")
            source_leaf = source_base / relative
            source_leaf.mkdir(parents=True)
            (source_leaf / "marker.txt").write_text("complete", encoding="utf-8")

            moved = relocate_family_results(
                source_base,
                destination_base,
                "threshold_only",
                allowed_root=root,
            )

            self.assertEqual(moved, 1)
            self.assertFalse(source_leaf.exists())
            self.assertEqual(
                (destination_base / relative / "marker.txt").read_text(),
                "complete",
            )

    def test_refresh_seed_paths_repairs_relocated_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary) / "shared" / "setup" / "dt"
            run_dir = output_root / "seed_123"
            run_dir.mkdir(parents=True)
            (run_dir / "selected_checkpoint.json").write_text(
                json.dumps(
                    {
                        "selected_step": 39_500,
                        "selected_checkpoint_dir": "C:/old/location/checkpoint",
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "123_eval.json").write_text(
                json.dumps(
                    [
                        {
                            "step": 39_500,
                            "checkpoint_dir": "C:/old/location/checkpoint",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            refresh_seed_paths(output_root, 123)

            selection = json.loads(
                (run_dir / "selected_checkpoint.json").read_text()
            )
            evaluation = json.loads((run_dir / "123_eval.json").read_text())
            expected = str(run_dir / "checkpoints" / "step_0039500")
            self.assertEqual(selection["selected_checkpoint_dir"], expected)
            self.assertEqual(evaluation[0]["checkpoint_dir"], expected)

    def test_completion_requires_final_selection_and_eval_block(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "seed_123"
            checkpoint = run_dir / "checkpoints" / "step_0039500"
            checkpoint.mkdir(parents=True)
            for name in ("model.pt", "optimizer.pt", "training_state.pt"):
                (checkpoint / name).touch()
            (run_dir / "123_eval.json").write_text("[]", encoding="utf-8")
            (run_dir / "123_loss.json").write_text("[]", encoding="utf-8")
            (run_dir / "timing.json").write_text(
                json.dumps(
                    {
                        "completed_train_steps": MAX_STEPS,
                        "lr_schedule": LR_SCHEDULE,
                        "learning_rate": LEARNING_RATE,
                        "weight_decay": WEIGHT_DECAY,
                        "warmup_steps": WARMUP_STEPS,
                        "context_len": CONTEXT_LENGTH,
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "selected_checkpoint.json").write_text(
                json.dumps(
                    {
                        "selected_step": 39_500,
                        "selection_end_step": SELECTION_END_STEP,
                    }
                ),
                encoding="utf-8",
            )
            reevaluation = run_dir / "selected_checkpoint_eval_200.json"
            reevaluation.write_text(
                json.dumps({"evaluation_seed": REEVAL_SEED}), encoding="utf-8"
            )
            self.assertTrue(seed_is_complete(root, 123))
            reevaluation.write_text(
                json.dumps({"evaluation_seed": 20_000}), encoding="utf-8"
            )
            self.assertFalse(seed_is_complete(root, 123))

    def test_completion_rejects_an_old_learning_rate_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "seed_123"
            checkpoint = run_dir / "checkpoints" / "step_0040000"
            checkpoint.mkdir(parents=True)
            for name in ("model.pt", "optimizer.pt", "training_state.pt"):
                (checkpoint / name).touch()
            (run_dir / "123_eval.json").write_text("[]", encoding="utf-8")
            (run_dir / "123_loss.json").write_text("[]", encoding="utf-8")
            (run_dir / "timing.json").write_text(
                json.dumps(
                    {
                        "completed_train_steps": MAX_STEPS,
                        "lr_schedule": "warmup_cosine",
                        "learning_rate": 3e-4,
                        "weight_decay": WEIGHT_DECAY,
                        "warmup_steps": WARMUP_STEPS,
                        "context_len": CONTEXT_LENGTH,
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "selected_checkpoint.json").write_text(
                json.dumps(
                    {
                        "selected_step": MAX_STEPS,
                        "selection_end_step": SELECTION_END_STEP,
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "selected_checkpoint_eval_200.json").write_text(
                json.dumps({"evaluation_seed": REEVAL_SEED}), encoding="utf-8"
            )
            self.assertFalse(seed_is_complete(root, 123))


if __name__ == "__main__":
    unittest.main()
