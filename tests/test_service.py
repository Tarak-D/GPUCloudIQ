import tempfile
import unittest
from pathlib import Path

import pandas as pd

from gpucloudiq.dataset import RESOURCE_FEATURES
from gpucloudiq.service import (
    dataset_summary,
    load_prepared_dataset,
    prediction_features,
)


class ServiceTests(unittest.TestCase):
    def _prepared_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "instance_sn": ["i1", "i2", "i3"],
                "app_name": ["a", "a", "b"],
                "role": ["HN", "CN", "HN"],
                "gpu_request": [1.0, 0.0, 1.0],
                "cpu_request": [1.0, 2.0, 3.0],
                "rdma_request": [1.0, 2.0, 3.0],
                "memory_request": [1.0, 2.0, 3.0],
                "disk_request": [1.0, 2.0, 3.0],
                "max_instance_per_node": [1.0, None, 3.0],
                "scheduling_delay": [5.0, None, 10.0],
                "runtime": [20.0, None, 30.0],
                "scheduled_time": [15.0, None, 20.0],
            }
        )

    def test_role_prediction_uses_only_resource_features(self) -> None:
        payload = {
            "cpu_request": 12,
            "rdma_request": 25,
            "memory_request": 120,
            "disk_request": 640,
            "max_instance_per_node": 8,
            "gpu_request": 1,
            "role": "HN",
        }

        features = prediction_features(payload)

        self.assertEqual(list(features.columns), RESOURCE_FEATURES)
        self.assertNotIn("gpu_request", features.columns)
        self.assertNotIn("role", features.columns)

    def test_summary_separates_requested_gpu_instances_and_lifecycle_coverage(self) -> None:
        summary = dataset_summary(self._prepared_frame())

        self.assertEqual(summary["instances"], 3)
        self.assertEqual(summary["gpu_instances"], 2)
        self.assertEqual(summary["cpu_only_instances"], 1)
        self.assertEqual(summary["lifecycle_rows"], 2)
        self.assertEqual(summary["median_runtime"], 25)

    def test_prepared_dataset_rejects_missing_downstream_columns(self) -> None:
        frame = self._prepared_frame().drop(columns=["scheduling_delay"])
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "prepared.csv"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(
                ValueError,
                "scheduling_delay",
            ):
                load_prepared_dataset(path)

    def test_prepared_dataset_rejects_malformed_numeric_values(self) -> None:
        frame = self._prepared_frame()
        frame["gpu_request"] = frame["gpu_request"].astype("string")
        frame.loc[0, "gpu_request"] = "not-a-number"
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "prepared.csv"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(
                ValueError,
                "gpu_request contains non-numeric",
            ):
                load_prepared_dataset(path)

    def test_summary_rejects_missing_columns_without_key_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            dataset_summary(pd.DataFrame({"role": ["HN"]}))

    def test_prediction_features_rejects_non_finite_requests(self) -> None:
        payload = {
            "cpu_request": 12,
            "rdma_request": 25,
            "memory_request": 120,
            "disk_request": 640,
            "max_instance_per_node": float("inf"),
        }
        with self.assertRaisesRegex(ValueError, "finite"):
            prediction_features(payload)


if __name__ == "__main__":
    unittest.main()
