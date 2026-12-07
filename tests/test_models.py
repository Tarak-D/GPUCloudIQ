import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from gpucloudiq.dataset import RESOURCE_FEATURES
from gpucloudiq.models import (
    _dump_model,
    _promote_training_outputs,
    _train_duration_regressor,
    load_model,
    train_models,
)


class ModelArtifactTests(unittest.TestCase):
    def test_versioned_model_must_match_metrics_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            model_path = output_dir / "role_classifier.joblib"
            _dump_model({"trained": True}, model_path, "run-one")
            metrics_path = output_dir / "metrics.json"
            metrics_path.write_text(
                json.dumps({"training_run_id": "run-one"}),
                encoding="utf-8",
            )

            self.assertEqual(load_model(model_path), {"trained": True})

            metrics_path.write_text(
                json.dumps({"training_run_id": "run-two"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_model(model_path)

    def test_legacy_model_remains_loadable_with_legacy_metrics(self) -> None:
        import joblib

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            model_path = output_dir / "role_classifier.joblib"
            joblib.dump({"legacy": True}, model_path)
            (output_dir / "metrics.json").write_text(
                json.dumps({"role_classifier": {"accuracy": 0.5}}),
                encoding="utf-8",
            )

            self.assertEqual(load_model(model_path), {"legacy": True})

    def test_untrainable_runtime_does_not_leave_stale_model_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "models"
            staging_dir = root / "staging"
            output_dir.mkdir()
            staging_dir.mkdir()
            (output_dir / "runtime_regressor.joblib").write_bytes(b"stale model")
            for name in (
                "role_classifier.joblib",
                "anomaly_detector.joblib",
                "metrics.json",
            ):
                (staging_dir / name).write_bytes(b"current run")

            frame = pd.DataFrame(
                {
                    **{column: [1.0] * 19 for column in RESOURCE_FEATURES},
                    "role": ["HN"] * 19,
                    "app_name": ["app"] * 19,
                    "scheduled_time": list(range(19)),
                    "runtime": [2.0] * 19,
                }
            )
            result = _train_duration_regressor(frame, staging_dir, "run-current")
            self.assertIsNone(result)
            self.assertFalse((staging_dir / "runtime_regressor.joblib").exists())

            _promote_training_outputs(staging_dir, output_dir)
            self.assertFalse((output_dir / "runtime_regressor.joblib").exists())

    def test_failed_artifact_promotion_restores_previous_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "models"
            staging_dir = root / "staging"
            output_dir.mkdir()
            staging_dir.mkdir()
            names = (
                "role_classifier.joblib",
                "runtime_regressor.joblib",
                "anomaly_detector.joblib",
                "metrics.json",
            )
            for name in names:
                (output_dir / name).write_bytes(f"old {name}".encode())
            for name in ("role_classifier.joblib", "anomaly_detector.joblib", "metrics.json"):
                (staging_dir / name).write_bytes(f"new {name}".encode())

            real_replace = os.replace
            calls = 0

            def fail_during_promotion(source: os.PathLike, target: os.PathLike) -> None:
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise OSError("simulated promotion failure")
                real_replace(source, target)

            with patch(
                "gpucloudiq.models.os.replace",
                side_effect=fail_during_promotion,
            ):
                with self.assertRaisesRegex(OSError, "simulated"):
                    _promote_training_outputs(staging_dir, output_dir)

            for name in names:
                self.assertEqual(
                    (output_dir / name).read_bytes(),
                    f"old {name}".encode(),
                )

    def test_training_run_removes_stale_runtime_model_when_not_trainable(self) -> None:
        rows = []
        index = 0
        for app_number in range(12):
            for role in ("CN", "HN"):
                for _ in range(2):
                    row = {
                        "cpu_request": float(index + 1),
                        "rdma_request": float(index % 7 + 1),
                        "memory_request": float(index % 11 + 1),
                        "disk_request": float(index % 13 + 1),
                        "max_instance_per_node": 8.0,
                        "role": role,
                        "app_name": f"app-{app_number}",
                        "scheduled_time": float(index) if index < 10 else None,
                        "runtime": float(index + 1) if index < 10 else None,
                    }
                    rows.append(row)
                    index += 1

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path = root / "prepared.csv"
            output_dir = root / "models"
            output_dir.mkdir()
            pd.DataFrame(rows).to_csv(dataset_path, index=False)
            (output_dir / "runtime_regressor.joblib").write_bytes(b"stale model")

            results = train_models(dataset_path, output_dir)
            metrics = json.loads((output_dir / "metrics.json").read_text())

            self.assertIsNone(results["runtime_regressor"])
            self.assertEqual(metrics["training_run_id"], results["training_run_id"])
            self.assertFalse((output_dir / "runtime_regressor.joblib").exists())
            self.assertIsNotNone(load_model(output_dir / "role_classifier.joblib"))
            self.assertIsNotNone(load_model(output_dir / "anomaly_detector.joblib"))


if __name__ == "__main__":
    unittest.main()
