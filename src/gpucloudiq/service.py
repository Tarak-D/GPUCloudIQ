"""Shared data and capacity calculations for the dashboard and HTTP API."""

import math
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from gpucloudiq.dataset import RESOURCE_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "gpu_instances.csv"
DEFAULT_MODELS = PROJECT_ROOT / "models"

PREPARED_DATASET_COLUMNS = {
    *RESOURCE_FEATURES,
    "role",
    "app_name",
    "instance_sn",
    "gpu_request",
    "scheduling_delay",
    "runtime",
    "scheduled_time",
}
NUMERIC_DATASET_COLUMNS = {
    *RESOURCE_FEATURES,
    "gpu_request",
    "scheduling_delay",
    "runtime",
    "scheduled_time",
}
REQUIRED_RESOURCE_COLUMNS = {
    "cpu_request",
    "rdma_request",
    "memory_request",
    "disk_request",
    "gpu_request",
}


class CapacityScenarioRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    available_gpu_count: int = Field(gt=0)
    horizon_hours: float = Field(gt=0)
    forecast_demand_gpus: float = Field(ge=0)
    hourly_price_per_gpu: float = Field(ge=0)


class CapacityScenarioResult(BaseModel):
    estimated_capacity_gpu_hours: float
    estimated_forecast_gpu_hours: float
    estimated_idle_gpu_hours: float
    estimated_capacity_cost: float
    estimated_forecast_cost: float
    capacity_gap_gpus: float
    assumptions: list[str]


def calculate_capacity_scenario(
    request: CapacityScenarioRequest,
) -> CapacityScenarioResult:
    capacity_gpu_hours = request.available_gpu_count * request.horizon_hours
    forecast_gpu_hours = (
        min(request.forecast_demand_gpus, request.available_gpu_count)
        * request.horizon_hours
    )
    idle_gpu_hours = max(capacity_gpu_hours - forecast_gpu_hours, 0.0)
    return CapacityScenarioResult(
        estimated_capacity_gpu_hours=capacity_gpu_hours,
        estimated_forecast_gpu_hours=forecast_gpu_hours,
        estimated_idle_gpu_hours=idle_gpu_hours,
        estimated_capacity_cost=capacity_gpu_hours * request.hourly_price_per_gpu,
        estimated_forecast_cost=forecast_gpu_hours * request.hourly_price_per_gpu,
        capacity_gap_gpus=max(
            request.forecast_demand_gpus - request.available_gpu_count,
            0.0,
        ),
        assumptions=[
            "Hourly price is user-supplied and is not actual cloud billing data.",
            "Forecast demand is a scenario input, not a model forecast.",
            "The dataset records GPU requests, not measured GPU utilization.",
            "GPU-hour estimates assume steady demand across the selected horizon.",
        ],
    )


def load_prepared_dataset(path: Path = DEFAULT_DATASET) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            "Prepared dataset not found. Run `gpucloudiq demo` first."
        )
    try:
        frame = pd.read_csv(path, low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError("Prepared dataset is not a readable CSV file") from error
    return validate_prepared_dataset(frame)


def validate_prepared_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the prepared columns and values used by the dashboard and API."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Prepared dataset must be a pandas DataFrame")
    missing = PREPARED_DATASET_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            "Prepared dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )
    if frame.empty:
        raise ValueError("Prepared dataset contains no instances")

    frame = frame.copy()
    for column in ("instance_sn", "role", "app_name"):
        frame[column] = frame[column].astype("string").str.strip()
        if frame[column].isna().any() or frame[column].eq("").any():
            raise ValueError(f"Prepared dataset contains missing {column} values")

    if frame["instance_sn"].duplicated().any():
        raise ValueError("Prepared dataset instance_sn values must be unique")
    invalid_roles = sorted(set(frame["role"].unique()) - {"CN", "HN"})
    if invalid_roles:
        raise ValueError(
            "Prepared dataset contains unsupported role values: "
            + ", ".join(invalid_roles)
        )

    for column in NUMERIC_DATASET_COLUMNS:
        original = frame[column]
        numeric = pd.to_numeric(original, errors="coerce")
        malformed = original.notna() & numeric.isna()
        if malformed.any():
            raise ValueError(
                f"Prepared dataset column {column} contains non-numeric values"
            )
        if numeric.isin([float("inf"), float("-inf")]).any():
            raise ValueError(
                f"Prepared dataset column {column} contains non-finite values"
            )
        frame[column] = numeric

    for column in REQUIRED_RESOURCE_COLUMNS:
        if frame[column].isna().any():
            raise ValueError(
                f"Prepared dataset column {column} contains missing values"
            )
        if frame[column].lt(0).any():
            raise ValueError(
                f"Prepared dataset column {column} contains negative values"
            )
    if frame["max_instance_per_node"].dropna().lt(0).any():
        raise ValueError(
            "Prepared dataset column max_instance_per_node contains negative values"
        )
    if frame["scheduling_delay"].dropna().lt(0).any():
        raise ValueError("Prepared dataset contains negative scheduling delays")
    if frame["runtime"].dropna().le(0).any():
        raise ValueError("Prepared dataset contains non-positive runtimes")

    return frame


def dataset_summary(frame: pd.DataFrame) -> dict[str, Any]:
    frame = validate_prepared_dataset(frame)
    gpu_instances = int(frame["gpu_request"].gt(0).sum())
    delays = frame["scheduling_delay"].dropna()
    runtimes = frame["runtime"].dropna()
    return {
        "instances": int(len(frame)),
        "applications": int(frame["app_name"].nunique()),
        "gpu_instances": gpu_instances,
        "cpu_only_instances": int(len(frame) - gpu_instances),
        "requested_gpus": float(frame["gpu_request"].sum()),
        "median_scheduling_delay": (
            float(delays.median()) if not delays.empty else None
        ),
        "median_runtime": (
            float(runtimes.median()) if not runtimes.empty else None
        ),
        "lifecycle_rows": int(frame["runtime"].notna().sum()),
        "role_counts": {
            str(role): int(count)
            for role, count in frame["role"].value_counts().items()
        },
    }


def prediction_features(payload: dict[str, Any]) -> pd.DataFrame:
    """Build the role classifier feature row without accepting target leakage."""
    missing = [column for column in RESOURCE_FEATURES if column not in payload]
    if missing:
        raise ValueError("Missing classifier features: " + ", ".join(missing))
    try:
        values = {column: float(payload[column]) for column in RESOURCE_FEATURES}
    except (TypeError, ValueError) as error:
        raise ValueError("Resource requests must be numeric") from error
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("Resource requests must be finite")
    if any(value < 0 for value in values.values()):
        raise ValueError("Resource requests must be non-negative")
    return pd.DataFrame([values], columns=RESOURCE_FEATURES)
