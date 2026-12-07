"""Shared data and capacity calculations for the dashboard and HTTP API."""

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from gpucloudiq.dataset import RESOURCE_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "gpu_instances.csv"
DEFAULT_MODELS = PROJECT_ROOT / "models"


class CapacityScenarioRequest(BaseModel):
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
            f"Prepared dataset not found: {path}. Run `gpucloudiq demo` first."
        )
    frame = pd.read_csv(path, low_memory=False)
    missing = set(RESOURCE_FEATURES + ["role", "app_name"]) - set(frame.columns)
    if missing:
        raise ValueError(
            "Prepared dataset is missing columns: " + ", ".join(sorted(missing))
        )
    return frame


def dataset_summary(frame: pd.DataFrame) -> dict[str, Any]:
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
    values = {column: payload[column] for column in RESOURCE_FEATURES}
    if any(float(value) < 0 for value in values.values()):
        raise ValueError("Resource requests must be non-negative")
    return pd.DataFrame([values], columns=RESOURCE_FEATURES)
