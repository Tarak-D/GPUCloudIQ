import unittest

from gpucloudiq.dataset import RESOURCE_FEATURES
from gpucloudiq.service import dataset_summary, prediction_features


class ServiceTests(unittest.TestCase):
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
        import pandas as pd

        summary = dataset_summary(
            pd.DataFrame(
                {
                    "instance_sn": ["i1", "i2", "i3"],
                    "app_name": ["a", "a", "b"],
                    "gpu_request": [1.0, 0.0, 1.0],
                    "role": ["HN", "CN", "HN"],
                    "scheduling_delay": [5.0, None, 10.0],
                    "runtime": [20.0, None, 30.0],
                }
            )
        )

        self.assertEqual(summary["instances"], 3)
        self.assertEqual(summary["gpu_instances"], 2)
        self.assertEqual(summary["cpu_only_instances"], 1)
        self.assertEqual(summary["lifecycle_rows"], 2)
        self.assertEqual(summary["median_runtime"], 25)


if __name__ == "__main__":
    unittest.main()
