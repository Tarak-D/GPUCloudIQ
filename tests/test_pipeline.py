import tempfile
import unittest
from pathlib import Path

import duckdb

from gpucloudiq.pipeline import (
    TraceSchemaError,
    build_pod_hourly_aggregates,
)


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source = self.root / "source"
        self.partition = self.source / "day=0" / "hour=00"
        self.partition.mkdir(parents=True)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_trace(self, columns: str, day: int = 0) -> None:
        partition = self.source / f"day={day}" / "hour=00"
        partition.mkdir(parents=True, exist_ok=True)
        parquet_path = partition / "part.parquet"
        with duckdb.connect() as connection:
            connection.execute(
                f"COPY (SELECT {columns}) TO ? (FORMAT PARQUET)",
                [str(parquet_path)],
            )

    def test_creates_aggregates_for_selected_days(self) -> None:
        self._write_trace(
            "'A100' AS gpu_spec_public, 'training' AS job_type_public, "
            "'genai' AS model_type_public, 'HP' AS priority_class, "
            "1.0 AS gpu_request, 0.5 AS used_gpu_hours, "
            "0.4 AS avg_gpu_sm_util"
        )
        self._write_trace(
            "'A100' AS gpu_spec_public, 'training' AS job_type_public, "
            "'genai' AS model_type_public, 'HP' AS priority_class, "
            "3.0 AS gpu_request, 2.0 AS used_gpu_hours, "
            "0.8 AS avg_gpu_sm_util",
            day=1,
        )
        hourly_path, workload_path = build_pod_hourly_aggregates(
            self.source,
            self.root / "processed",
            0,
            0,
        )
        with duckdb.connect() as connection:
            hourly = connection.execute(
                "SELECT day, hour, requested_gpu_hours, used_gpu_hours, "
                "avg_gpu_sm_util FROM read_parquet(?)",
                [str(hourly_path)],
            ).fetchone()
            workload_count = connection.execute(
                "SELECT count(*) FROM read_parquet(?)",
                [str(workload_path)],
            ).fetchone()[0]

        self.assertEqual(hourly, ("0", "00", 1.0, 0.5, 0.4))
        self.assertEqual(workload_count, 1)

    def test_rejects_missing_required_columns(self) -> None:
        self._write_trace("'A100' AS gpu_spec_public")
        with self.assertRaisesRegex(TraceSchemaError, "gpu_request"):
            build_pod_hourly_aggregates(
                self.source,
                self.root / "processed",
                0,
                0,
            )

    def test_rejects_invalid_day_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "day range"):
            build_pod_hourly_aggregates(
                self.source,
                self.root / "processed",
                2,
                1,
            )


if __name__ == "__main__":
    unittest.main()
