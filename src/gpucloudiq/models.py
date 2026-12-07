"""Leakage-aware training and evaluation for the compact DLRM instance trace."""

import json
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


def _train_classifier(frame: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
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
    joblib.dump(model, output_dir / "role_classifier.joblib")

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
    joblib.dump(model, output_dir / "runtime_regressor.joblib")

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


def _train_anomaly_detector(frame: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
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
    joblib.dump(model, output_dir / "anomaly_detector.joblib")
    return {
        "model": "IsolationForest",
        "purpose": "flag the configured lowest 5% of resource-pattern scores for review",
        "training_rows": len(usable),
        "flagged_training_rows": int((labels == -1).sum()),
        "features": RESOURCE_FEATURES,
        "warning": "Flags are unusual resource patterns, not proof of failure.",
    }


def train_models(dataset_path: Path, output_dir: Path) -> dict[str, Any]:
    """Train and evaluate the supported role, runtime, and anomaly models."""
    dataset_path = dataset_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    frame = pd.read_csv(dataset_path, low_memory=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "dataset_source": DATASET_PAGE,
        "dataset_license": "MIT (as listed on Kaggle dataset page)",
        "dataset": str(dataset_path),
        "rows": int(len(frame)),
        "role_classifier": _train_classifier(frame, output_dir),
        "runtime_regressor": _train_duration_regressor(frame, output_dir),
        "anomaly_detector": _train_anomaly_detector(frame, output_dir),
        "caveats": [
            "Dataset records are GPU-disaggregated DLRM instances, not hourly GPU telemetry.",
            "The classifier predicts the CN/HN role and deliberately excludes GPU request/limit.",
            "Runtime targets use only positive scheduled-to-deletion intervals.",
            "Anomaly flags are review candidates, not labeled faults.",
        ],
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(results, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return results


def load_model(path: Path) -> Any:
    """Load a persisted model, reporting a useful error when absent."""
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)
