"""HTTP API for GPUCloudIQ analytics and decision-support calculations."""

import json
import logging

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from gpucloudiq.dataset import RESOURCE_FEATURES
from gpucloudiq.models import load_model, load_model_metrics
from gpucloudiq.service import (
    DEFAULT_MODELS,
    CapacityScenarioRequest,
    CapacityScenarioResult,
    calculate_capacity_scenario,
    dataset_summary,
    load_prepared_dataset,
    prediction_features,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="GPUCloudIQ API",
    description="GPU infrastructure metrics and assumption-based capacity scenarios.",
    version="0.1.0",
)


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": "Request validation failed"},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request,
    error: Exception,
) -> JSONResponse:
    logger.error(
        "Unhandled API error for %s %s",
        request.method,
        request.url.path,
        exc_info=(type(error), error, error.__traceback__),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/api/v1/capacity-scenarios",
    response_model=CapacityScenarioResult,
)
def capacity_scenario(
    request: CapacityScenarioRequest,
) -> CapacityScenarioResult:
    return calculate_capacity_scenario(request)


class RolePredictionRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    cpu_request: float = Field(ge=0)
    rdma_request: float = Field(ge=0)
    memory_request: float = Field(ge=0)
    disk_request: float = Field(ge=0)
    max_instance_per_node: float = Field(ge=0)


class RuntimePredictionRequest(RolePredictionRequest):
    role: str
    app_name: str


@app.get("/api/v1/summary")
def summary() -> dict[str, object]:
    try:
        return dataset_summary(load_prepared_dataset())
    except (FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(
            status_code=503,
            detail="Prepared dataset is unavailable or invalid.",
        ) from error


@app.get("/api/v1/workloads")
def workloads(limit: int = Query(default=20, ge=1, le=200)) -> list[dict[str, object]]:
    try:
        frame = load_prepared_dataset()
    except (FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(
            status_code=503,
            detail="Prepared dataset is unavailable or invalid.",
        ) from error
    result = (
        frame.groupby(["app_name", "role"], as_index=False)
        .agg(
            instances=("instance_sn", "count"),
            requested_gpus=("gpu_request", "sum"),
            mean_cpu_request=("cpu_request", "mean"),
            mean_memory_request=("memory_request", "mean"),
        )
        .sort_values("instances", ascending=False)
        .head(limit)
    )
    return result.to_dict(orient="records")


@app.post("/api/v1/predict/role")
def predict_role(request: RolePredictionRequest) -> dict[str, object]:
    try:
        features = prediction_features(request.model_dump())
        model = load_model(DEFAULT_MODELS / "role_classifier.joblib")
        probabilities = model.predict_proba(features)[0]
        classes = model.named_steps["estimator"].classes_
        return {
            "predicted_role": str(model.predict(features)[0]),
            "class_probabilities": {
                str(role): float(probability)
                for role, probability in zip(classes, probabilities)
            },
            "features_used": RESOURCE_FEATURES,
        }
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        raise HTTPException(
            status_code=503,
            detail="Role prediction is unavailable; verify the model artifacts.",
        ) from error


@app.post("/api/v1/predict/runtime")
def predict_runtime(request: RuntimePredictionRequest) -> dict[str, object]:
    features = pd.DataFrame(
        [
            {
                **{
                    column: getattr(request, column)
                    for column in RESOURCE_FEATURES
                },
                "role": request.role,
                "app_name": request.app_name,
            }
        ]
    )
    try:
        metrics = load_model_metrics(DEFAULT_MODELS / "metrics.json")
        runtime_metrics = metrics.get("runtime_regressor")
        if not isinstance(runtime_metrics, dict):
            raise HTTPException(
                status_code=503,
                detail="Runtime prediction is unavailable for this training run.",
            )
        model = load_model(DEFAULT_MODELS / "runtime_regressor.joblib")
        estimate = max(float(np.expm1(model.predict(features)[0])), 0.0)
        return {
            "estimated_runtime": estimate,
            "unit": "trace timestamp units",
            "status": (
                "validated"
                if runtime_metrics.get("operationally_validated", False)
                else "experimental"
            ),
            "warning": (
                "Experimental estimate; review the held-out model-versus-median "
                "baseline metrics before using it."
            ),
        }
    except HTTPException:
        raise
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        raise HTTPException(
            status_code=503,
            detail="Runtime prediction is unavailable; verify the model artifacts.",
        ) from error


@app.get("/api/v1/anomalies")
def anomalies(limit: int = Query(default=20, ge=1, le=500)) -> dict[str, object]:
    try:
        frame = load_prepared_dataset()
        model = load_model(DEFAULT_MODELS / "anomaly_detector.joblib")
    except (FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(
            status_code=503,
            detail="Anomaly analysis is unavailable; verify the dataset and model artifacts.",
        ) from error
    candidates = frame.copy()
    candidates["anomaly_score"] = model.decision_function(
        frame[RESOURCE_FEATURES]
    )
    candidates = candidates.nsmallest(limit, "anomaly_score")
    columns = [
        "instance_sn",
        "role",
        "app_name",
        *RESOURCE_FEATURES,
        "anomaly_score",
    ]
    return {
        "warning": "Unusual resource patterns for investigation; not confirmed failures.",
        "candidates": json.loads(
            candidates[columns].to_json(orient="records")
        ),
    }


@app.get("/api/v1/model-metrics")
def model_metrics() -> dict[str, object]:
    try:
        return load_model_metrics(DEFAULT_MODELS / "metrics.json")
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail="Model evaluation report is unavailable. Run `gpucloudiq demo` first.",
        ) from error
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500,
            detail="Model evaluation report is unreadable.",
        ) from error
