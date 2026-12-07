"""HTTP API for GPUCloudIQ analytics and decision-support calculations."""

import json

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from gpucloudiq.dataset import RESOURCE_FEATURES
from gpucloudiq.models import load_model
from gpucloudiq.service import (
    DEFAULT_MODELS,
    CapacityScenarioRequest,
    CapacityScenarioResult,
    calculate_capacity_scenario,
    dataset_summary,
    load_prepared_dataset,
    prediction_features,
)

app = FastAPI(
    title="GPUCloudIQ API",
    description="GPU infrastructure metrics and assumption-based capacity scenarios.",
    version="0.1.0",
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
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/v1/workloads")
def workloads(limit: int = Query(default=20, ge=1, le=200)) -> list[dict[str, object]]:
    try:
        frame = load_prepared_dataset()
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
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
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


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
        model = load_model(DEFAULT_MODELS / "runtime_regressor.joblib")
        estimate = max(float(np.expm1(model.predict(features)[0])), 0.0)
        return {
            "estimated_runtime": estimate,
            "unit": "trace timestamp units",
            "status": (
                "validated"
                if json.loads(
                    (DEFAULT_MODELS / "metrics.json").read_text(encoding="utf-8")
                )["runtime_regressor"]["operationally_validated"]
                else "experimental"
            ),
            "warning": (
                "Experimental estimate; review the held-out model-versus-median "
                "baseline metrics before using it."
            ),
        }
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/v1/anomalies")
def anomalies(limit: int = Query(default=20, ge=1, le=500)) -> dict[str, object]:
    try:
        frame = load_prepared_dataset()
        model = load_model(DEFAULT_MODELS / "anomaly_detector.joblib")
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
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
    metrics_path = DEFAULT_MODELS / "metrics.json"
    if not metrics_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model evaluation report not found. Run `gpucloudiq demo` first.",
        )
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read model evaluation report: {error}",
        ) from error
