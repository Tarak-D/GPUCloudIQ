"""Download and prepare the compact public GPU-disaggregated DLRM trace."""

import csv
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATASET_PAGE = (
    "https://www.kaggle.com/datasets/"
    "mdsultanulislamovi/alibaba-gpu-cluster-dataset-2025"
)
DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "mdsultanulislamovi/alibaba-gpu-cluster-dataset-2025"
    "?datasetVersionNumber=1"
)
CSV_FILENAME = "disaggregated_DLRM_trace.csv"
REQUIRED_COLUMNS = {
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
}
RESOURCE_FEATURES = [
    "cpu_request",
    "rdma_request",
    "memory_request",
    "disk_request",
    "max_instance_per_node",
]
NUMERIC_COLUMNS = [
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


class DatasetSchemaError(ValueError):
    """Raised when the downloaded trace does not match the published schema."""


class DatasetDownloadError(RuntimeError):
    """Raised when the remote dataset cannot be downloaded or read safely."""


def download_dataset(output_dir: Path) -> Path:
    """Download, validate, and atomically replace the public trace CSV."""
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / CSV_FILENAME

    request = urllib.request.Request(
        DOWNLOAD_URL,
        headers={"User-Agent": "GPUCloudIQ/0.1 dataset downloader"},
    )
    with tempfile.TemporaryDirectory(
        prefix=".gpucloudiq-download-",
        dir=output_dir,
    ) as temporary_directory:
        temporary_dir = Path(temporary_directory)
        temporary_archive = temporary_dir / "gpu_trace_download.zip"
        temporary_csv = temporary_dir / CSV_FILENAME
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                with temporary_archive.open("wb") as target:
                    shutil.copyfileobj(response, target)
        except (urllib.error.URLError, ConnectionError) as error:
            raise DatasetDownloadError(
                "Could not download the GPU dataset from Kaggle"
            ) from error
        except TimeoutError as error:
            raise DatasetDownloadError(
                "The GPU dataset download timed out"
            ) from error

        try:
            with zipfile.ZipFile(temporary_archive) as archive:
                members = [
                    member
                    for member in archive.infolist()
                    if Path(member.filename).name == CSV_FILENAME
                    and not member.is_dir()
                ]
                if len(members) != 1:
                    raise DatasetSchemaError(
                        f"Expected exactly one {CSV_FILENAME} in dataset archive"
                    )
                with archive.open(members[0]) as source, temporary_csv.open(
                    "wb"
                ) as target:
                    shutil.copyfileobj(source, target)
        except (
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            EOFError,
            RuntimeError,
        ) as error:
            raise DatasetDownloadError(
                "The downloaded GPU dataset archive is invalid or unreadable"
            ) from error

        inspect_dataset(temporary_csv)
        os.replace(temporary_csv, csv_path)

    return csv_path


def inspect_dataset(path: Path) -> pd.DataFrame:
    """Read the trace and check the published fields and values."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {path}")

    frame = pd.read_csv(path, low_memory=False)
    if frame.empty:
        raise DatasetSchemaError("Dataset contains no instances")
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise DatasetSchemaError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )
    if frame["instance_sn"].isna().any() or frame["instance_sn"].duplicated().any():
        raise DatasetSchemaError("instance_sn values must be present and unique")

    if frame["role"].isna().any() or frame["app_name"].isna().any():
        raise DatasetSchemaError("role and app_name values must be present")
    frame["role"] = frame["role"].astype(str).str.strip()
    roles = set(frame["role"].dropna().unique())
    if roles - {"CN", "HN"} or not roles:
        raise DatasetSchemaError(f"Unexpected role values: {sorted(roles)}")

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in [
        "cpu_request",
        "rdma_request",
        "memory_request",
        "disk_request",
        "gpu_request",
    ]:
        if frame[column].isna().any():
            raise DatasetSchemaError(
                f"Required resource field contains missing values: {column}"
            )
        if (frame[column] < 0).any():
            raise DatasetSchemaError(
                f"Required resource field contains negative values: {column}"
            )

    density_cap = frame["max_instance_per_node"]
    if (density_cap < -1).any():
        raise DatasetSchemaError(
            "max_instance_per_node has an unsupported value below the -1 sentinel"
        )
    frame["max_instance_per_node"] = density_cap.mask(density_cap == -1)

    return frame


def prepare_dataset(source_path: Path, output_path: Path) -> pd.DataFrame:
    """Validate, derive supported lifecycle measures, and save a clean CSV."""
    frame = inspect_dataset(source_path)
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame["scheduling_delay"] = frame["scheduled_time"] - frame["creation_time"]
    frame["scheduling_delay"] = frame["scheduling_delay"].where(
        frame["creation_time"].notna()
        & frame["scheduled_time"].notna()
        & frame["scheduling_delay"].ge(0)
    )
    frame["runtime"] = (
        frame["deletion_time"] - frame["scheduled_time"]
    ).where(frame["scheduled_time"].notna() & frame["deletion_time"].notna())
    frame.loc[frame["runtime"] <= 0, "runtime"] = float("nan")
    frame["gpu_allocated"] = frame["gpu_request"].gt(0)
    frame.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)
    return frame
