import csv
import io
import math
import shutil
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch

from gpucloudiq.dataset import (
    CSV_FILENAME,
    DatasetDownloadError,
    DatasetSchemaError,
    download_dataset,
    prepare_dataset,
)


FIELDNAMES = [
    "instance_sn",
    "role",
    "app_name",
    "cpu_request",
    "cpu_limit",
    "gpu_request",
    "gpu_limit",
    "rdma_request",
    "rdma_limit",
    "memory_request",
    "memory_limit",
    "disk_request",
    "disk_limit",
    "max_instance_per_node",
    "creation_time",
    "scheduled_time",
    "deletion_time",
]


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source = self.root / "trace.csv"
        self.output = self.root / "prepared.csv"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write(self, rows: list[dict[str, str]]) -> None:
        with self.source.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

    def _archive(self, csv_content: bytes) -> bytes:
        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, "w") as archive:
            archive.writestr(CSV_FILENAME, csv_content)
        return archive_buffer.getvalue()

    def _row(
        self,
        instance: str,
        creation: str = "10",
        scheduled: str = "15",
        deletion: str = "35",
    ) -> dict[str, str]:
        return {
            "instance_sn": instance,
            "role": "HN",
            "app_name": "app_0",
            "cpu_request": "12",
            "cpu_limit": "12",
            "gpu_request": "1",
            "gpu_limit": "1",
            "rdma_request": "25",
            "rdma_limit": "25",
            "memory_request": "120",
            "memory_limit": "120",
            "disk_request": "640",
            "disk_limit": "800",
            "max_instance_per_node": "8",
            "creation_time": creation,
            "scheduled_time": scheduled,
            "deletion_time": deletion,
        }

    def test_derives_lifecycle_measures_and_ignores_invalid_runtime(self) -> None:
        self._write(
            [
                self._row("one"),
                self._row("two", creation="", scheduled="15", deletion="10"),
            ]
        )
        frame = prepare_dataset(self.source, self.output)

        self.assertEqual(frame.loc[0, "scheduling_delay"], 5)
        self.assertEqual(frame.loc[0, "runtime"], 20)
        self.assertTrue(frame.loc[0, "gpu_allocated"])
        self.assertTrue(math.isnan(frame.loc[1, "runtime"]))
        self.assertTrue(self.output.is_file())

    def test_rejects_duplicate_instance_ids(self) -> None:
        self._write([self._row("same"), self._row("same")])
        with self.assertRaisesRegex(DatasetSchemaError, "unique"):
            prepare_dataset(self.source, self.output)

    def test_rejects_missing_schema_fields(self) -> None:
        self.source.write_text("instance_sn,role\n1,HN\n", encoding="utf-8")
        with self.assertRaisesRegex(DatasetSchemaError, "app_name"):
            prepare_dataset(self.source, self.output)

    def test_treats_no_density_cap_sentinel_as_missing(self) -> None:
        row = self._row("one")
        row["max_instance_per_node"] = "-1"
        self._write([row])
        frame = prepare_dataset(self.source, self.output)

        self.assertTrue(math.isnan(frame.loc[0, "max_instance_per_node"]))

    def test_download_replaces_dataset_only_after_validation(self) -> None:
        self._write([self._row("old")])
        target = self.root / CSV_FILENAME
        shutil.copyfile(self.source, target)
        self._write([self._row("new")])
        archive_bytes = self._archive(self.source.read_bytes())

        with patch(
            "gpucloudiq.dataset.urllib.request.urlopen",
            return_value=io.BytesIO(archive_bytes),
        ):
            downloaded = download_dataset(self.root)

        self.assertEqual(downloaded, target)
        self.assertEqual(downloaded.read_bytes(), self.source.read_bytes())
        self.assertFalse(list(self.root.glob(".gpucloudiq-download-*")))

    def test_network_failure_preserves_existing_dataset(self) -> None:
        self._write([self._row("valid")])
        target = self.root / CSV_FILENAME
        shutil.copyfile(self.source, target)
        previous_content = target.read_bytes()

        with patch(
            "gpucloudiq.dataset.urllib.request.urlopen",
            side_effect=urllib.error.URLError("offline"),
        ):
            with self.assertRaises(DatasetDownloadError):
                download_dataset(self.root)

        self.assertEqual(target.read_bytes(), previous_content)
        self.assertFalse(list(self.root.glob(".gpucloudiq-download-*")))

    def test_invalid_archive_preserves_existing_dataset(self) -> None:
        self._write([self._row("valid")])
        target = self.root / CSV_FILENAME
        shutil.copyfile(self.source, target)
        previous_content = target.read_bytes()

        with patch(
            "gpucloudiq.dataset.urllib.request.urlopen",
            return_value=io.BytesIO(b"not a zip archive"),
        ):
            with self.assertRaises(DatasetDownloadError):
                download_dataset(self.root)

        self.assertEqual(target.read_bytes(), previous_content)
        self.assertFalse(list(self.root.glob(".gpucloudiq-download-*")))

    def test_invalid_csv_in_archive_preserves_existing_dataset(self) -> None:
        self._write([self._row("valid")])
        target = self.root / CSV_FILENAME
        shutil.copyfile(self.source, target)
        previous_content = target.read_bytes()

        with patch(
            "gpucloudiq.dataset.urllib.request.urlopen",
            return_value=io.BytesIO(self._archive(b"instance_sn,role\n1,HN\n")),
        ):
            with self.assertRaises(DatasetSchemaError):
                download_dataset(self.root)

        self.assertEqual(target.read_bytes(), previous_content)
        self.assertFalse(list(self.root.glob(".gpucloudiq-download-*")))


if __name__ == "__main__":
    unittest.main()
