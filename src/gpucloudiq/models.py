"""Leakage-aware training and evaluation for the compact DLRM instance trace."""

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from gpucloudiq.dataset import DATASET_PAGE, RESOURCE_FEATURES

CLASSIFIER_FEATURES = RESOURCE_FEATURES
REGRESSION_NUMERIC_FEATURES = RESOURCE_FEATURES
REGRESSION_CATEGORICAL_FEATURES = ["role", "app_name"]
MODEL_ARTIFACTS = (
    "role_classifier.joblib",
    "runtime_regressor.joblib",
    "anomaly_detector.joblib",
    "metrics.json",
)
MODEL_ARTIFACT_MARKER = "__gpucloudiq_artifact__"


def _preprocessor(
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    transformers: list[tuple[str, Pipeline, list[str]]] = [
        (
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median"))]),
            numeric_features,
        )
    ]
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="most_frequent"),
                        ),
                        (
                            "one_hot",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical_features,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def _dump_model(model: Any, path: Path, run_id: str) -> None:
    joblib.dump(
        {
            MODEL_ARTIFACT_MARKER: True,
            "run_id": run_id,
            "model": model,
        },
        path,
    )


def _classification_split(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out entire apps so classifier evaluation tests unseen services."""
    splitter = GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=42)
    labels = frame["role"]
    for train_idx, test_idx in splitter.split(
        frame,
        labels,
        groups=frame["app_name"],
    ):
        if labels.iloc[train_idx].nunique() == 2 and labels.iloc[test_idx].nunique() == 2:
            return train_idx, test_idx
    raise ValueError(
        "Could not make an app-grouped train/test split containing both roles"
    )


def _train_classifier(
    frame: pd.DataFrame,
    output_dir: Path,
    run_id: str,
) -> dict[str, Any]:
    usable = frame.dropna(subset=["role", "app_name"]).copy()
    train_idx, test_idx = _classification_split(usable)
    model = Pipeline(
        [
            ("preprocess", _preprocessor(CLASSIFIER_FEATURES)),
            (
                "estimator",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced_subsample",
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    x_train = usable.iloc[train_idx][CLASSIFIER_FEATURES]
    x_test = usable.iloc[test_idx][CLASSIFIER_FEATURES]
    y_train = usable.iloc[train_idx]["role"]
    y_test = usable.iloc[test_idx]["role"]
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    _dump_model(model, output_dir / "role_classifier.joblib", run_id)

    return {
        "model": "RandomForestClassifier",
        "target": "role (CN/HN)",
        "split": "20% held-out application groups; GPU request/limit excluded",
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "macro_precision": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "labels": sorted(str(value) for value in y_test.unique()),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=sorted(y_test.unique()),
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
        "features": CLASSIFIER_FEATURES,
    }


def _train_duration_regressor(
    frame: pd.DataFrame,
    output_dir: Path,
    run_id: str,
) -> dict[str, Any] | None:
    usable = frame.dropna(
        subset=REGRESSION_CATEGORICAL_FEATURES + ["scheduled_time", "runtime"]
    ).copy()
    usable = usable[usable["runtime"] > 0].sort_values("scheduled_time")
    if len(usable) < 20:
        return None

    split_at = int(len(usable) * 0.8)
    train = usable.iloc[:split_at]
    test = usable.iloc[split_at:]
    if train.empty or test.empty:
        return None

    feature_columns = REGRESSION_NUMERIC_FEATURES + REGRESSION_CATEGORICAL_FEATURES
    model = Pipeline(
        [
            (
                "preprocess",
                _preprocessor(
                    REGRESSION_NUMERIC_FEATURES,
                    REGRESSION_CATEGORICAL_FEATURES,
                ),
            ),
            (
                "estimator",
                RandomForestRegressor(
                    n_estimators=250,
                    min_samples_leaf=30,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train[feature_columns], np.log1p(train["runtime"]))
    predictions = np.maximum(
        np.expm1(model.predict(test[feature_columns])),
        0,
    )
    actual = test["runtime"].to_numpy()
    baseline = DummyRegressor(strategy="median")
    baseline.fit(train[feature_columns], train["runtime"])
    baseline_predictions = baseline.predict(test[feature_columns])
    model_mae = float(mean_absolute_error(actual, predictions))
    model_rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    baseline_mae = float(mean_absolute_error(actual, baseline_predictions))
    baseline_rmse = float(np.sqrt(mean_squared_error(actual, baseline_predictions)))
    _dump_model(model, output_dir / "runtime_regressor.joblib", run_id)

    return {
        "model": "RandomForestRegressor",
        "target": "runtime = deletion_time - scheduled_time; positive trace-time intervals only",
        "split": "chronological 80/20 by scheduled_time",
        "train_rows": len(train),
        "test_rows": len(test),
        "mae_trace_units": model_mae,
        "rmse_trace_units": model_rmse,
        "r2": float(r2_score(actual, predictions)),
        "median_baseline_mae_trace_units": baseline_mae,
        "median_baseline_rmse_trace_units": baseline_rmse,
        "operationally_validated": (
            model_mae < baseline_mae
            and model_rmse < baseline_rmse
            and r2_score(actual, predictions) > 0
        ),
        "features": feature_columns,
    }


def _train_anomaly_detector(
    frame: pd.DataFrame,
    output_dir: Path,
    run_id: str,
) -> dict[str, Any]:
    usable = frame.dropna(
        subset=[column for column in RESOURCE_FEATURES if column != "max_instance_per_node"]
    )[RESOURCE_FEATURES]
    if len(usable) < 10:
        raise ValueError("At least 10 rows are required for anomaly detection")
    model = Pipeline(
        [
            ("preprocess", _preprocessor(RESOURCE_FEATURES)),
            (
                "estimator",
                IsolationForest(
                    n_estimators=250,
                    contamination=0.05,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(usable)
    labels = model.predict(usable)
    _dump_model(model, output_dir / "anomaly_detector.joblib", run_id)
    return {
        "model": "IsolationForest",
        "purpose": "flag the configured lowest 5% of resource-pattern scores for review",
        "training_rows": len(usable),
        "flagged_training_rows": int((labels == -1).sum()),
        "features": RESOURCE_FEATURES,
        "warning": "Flags are unusual resource patterns, not proof of failure.",
    }


def _promote_training_outputs(staging_dir: Path, output_dir: Path) -> None:
    """Replace one run's artifacts, rolling back if promotion fails."""
    required = {
        "role_classifier.joblib",
        "anomaly_detector.joblib",
        "metrics.json",
    }
    missing = sorted(name for name in required if not (staging_dir / name).is_file())
    if missing:
        raise RuntimeError(
            "Training did not produce required artifacts: " + ", ".join(missing)
        )

    backup_dir = staging_dir / ".previous"
    backup_dir.mkdir()
    output_dir.mkdir(parents=True, exist_ok=True)
    backed_up: list[str] = []
    installed: list[str] = []
    try:
        for name in MODEL_ARTIFACTS:
            target = output_dir / name
            previous = backup_dir / name
            staged = staging_dir / name
            if target.exists():
                os.replace(target, previous)
                backed_up.append(name)
            if staged.exists():
                os.replace(staged, target)
                installed.append(name)
    except OSError as error:
        rollback_errors: list[OSError] = []
        for name in reversed(installed):
            try:
                (output_dir / name).unlink(missing_ok=True)
            except OSError as rollback_error:
                rollback_errors.append(rollback_error)
        for name in reversed(backed_up):
            try:
                os.replace(backup_dir / name, output_dir / name)
            except OSError as rollback_error:
                rollback_errors.append(rollback_error)
        if rollback_errors:
            raise RuntimeError(
                "Could not fully restore the previous model artifacts after a failed update"
            ) from error
        raise


def train_models(dataset_path: Path, output_dir: Path) -> dict[str, Any]:
    """Train and evaluate models, publishing artifacts only after a complete run."""
    dataset_path = dataset_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    frame = pd.read_csv(dataset_path, low_memory=False)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex

    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}.training-",
        dir=output_dir.parent,
    ) as temporary_directory:
        staging_dir = Path(temporary_directory)
        results: dict[str, Any] = {
            "training_run_id": run_id,
            "dataset_source": DATASET_PAGE,
            "dataset_license": "MIT (as listed on Kaggle dataset page)",
            "dataset": str(dataset_path),
            "rows": int(len(frame)),
            "role_classifier": _train_classifier(frame, staging_dir, run_id),
            "runtime_regressor": _train_duration_regressor(
                frame,
                staging_dir,
                run_id,
            ),
            "anomaly_detector": _train_anomaly_detector(frame, staging_dir, run_id),
            "caveats": [
                "Dataset records are GPU-disaggregated DLRM instances, not hourly GPU telemetry.",
                "The classifier predicts the CN/HN role and deliberately excludes GPU request/limit.",
                "Runtime targets use only positive scheduled-to-deletion intervals.",
                "Anomaly flags are review candidates, not labeled faults.",
            ],
        }
        (staging_dir / "metrics.json").write_text(
            json.dumps(results, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        _promote_training_outputs(staging_dir, output_dir)

    return results


def load_model_metrics(path: Path) -> dict[str, Any]:
    """Read a model report and reject unreadable or malformed report content."""
    if not path.is_file():
        raise FileNotFoundError("Model evaluation report not found")
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Model evaluation report is unreadable") from error
    if not isinstance(metrics, dict):
        raise ValueError("Model evaluation report must contain a JSON object")
    return metrics


def load_model(path: Path) -> Any:
    """Load a persisted model, reporting a useful error when absent."""
    if not path.is_file():
        raise FileNotFoundError("Model artifact not found")
    try:
        artifact = joblib.load(path)
    except (OSError, EOFError, ValueError, KeyError, AttributeError, ImportError) as error:
        raise ValueError("Model artifact is unreadable") from error

    metrics_path = path.parent / "metrics.json"
    metrics = load_model_metrics(metrics_path) if metrics_path.exists() else {}
    if isinstance(artifact, dict) and artifact.get(MODEL_ARTIFACT_MARKER) is True:
        if artifact.get("run_id") != metrics.get("training_run_id"):
            raise ValueError(
                "Model artifact does not match the current evaluation report"
            )
        if "model" not in artifact:
            raise ValueError("Model artifact does not contain a model")
        return artifact["model"]
    if metrics.get("training_run_id") is not None:
        raise ValueError(
            "Legacy model artifact does not match the current evaluation report"
        )
    return artifact
