"""Shared utility helpers for the Tourism Package Prediction MLOps project.

This module centralises reusable operations such as dataset summary
generation, data cleaning, encoding, metric computation and experiment
logging so that every pipeline module (registration, preparation, training,
evaluation) uses consistent logic.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

try:
    from src import config
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config

# --------------------------------------------------------------------------
# Dataset helpers
# --------------------------------------------------------------------------
def get_dataset_summary(dataframe: pd.DataFrame) -> dict:
    """Generate a structured summary of the dataset."""
    summary = {
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "feature_names": [str(col) for col in dataframe.columns],
        "data_types": {str(k): str(v) for k, v in dataframe.dtypes.items()},
        "missing_values": {str(k): int(v) for k, v in dataframe.isna().sum().items()},
        "memory_usage": {str(k): float(v) for k, v in dataframe.memory_usage(deep=True).items()},
        "target_column": str(config.TARGET_COLUMN),
    }
    if config.TARGET_COLUMN in dataframe.columns:
        summary["class_distribution"] = (
            dataframe[config.TARGET_COLUMN].value_counts().sort_index().to_dict()
        )
    return summary


def get_missing_values_report(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return the missing value count per column."""
    return dataframe.isna().sum()


# --------------------------------------------------------------------------
# Data cleaning helpers
# --------------------------------------------------------------------------
def drop_unwanted_columns(dataframe: pd.DataFrame, unwanted_columns: list) -> pd.DataFrame:
    """Remove columns that are not predictive (index / identifier columns)."""
    columns_to_drop = [col for col in unwanted_columns if col in dataframe.columns]
    return dataframe.drop(columns=columns_to_drop)


def handle_missing_values(
    dataframe: pd.DataFrame,
    categorical_columns: list,
    numeric_columns: list,
) -> pd.DataFrame:
    """Impute missing values: median for numeric, mode for categorical."""
    cleaned = dataframe.copy()
    for column in categorical_columns:
        if column in cleaned.columns and cleaned[column].isna().any():
            mode_value = cleaned[column].mode()[0] if not cleaned[column].mode().empty else "Unknown"
            cleaned[column] = cleaned[column].fillna(str(mode_value))
    for column in numeric_columns:
        if column in cleaned.columns and cleaned[column].isna().any():
            median_value = float(cleaned[column].median())
            cleaned[column] = cleaned[column].fillna(median_value)
    return cleaned


def normalize_categories(dataframe: pd.DataFrame, mappings: dict) -> pd.DataFrame:
    """Apply explicit cleaning rules that fix inconsistent category labels."""
    normalized = dataframe.copy()
    for column, value_map in mappings.items():
        if column in normalized.columns:
            for source_value, corrected_value in value_map.items():
                normalized[column] = normalized[column].replace(source_value, corrected_value)
    return normalized


def encode_categorical(dataframe: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Apply one-hot encoding to the configured categorical columns."""
    encoded = pd.get_dummies(dataframe, columns=list(columns))
    return encoded


# --------------------------------------------------------------------------
# Metrics helpers
# --------------------------------------------------------------------------
def compute_classification_metrics(
    y_true,
    y_pred,
    y_proba=None,
) -> dict:
    """Compute classification metrics: Accuracy, Precision, Recall, F1, ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, np.asarray(y_proba).ravel()))
    return metrics


# --------------------------------------------------------------------------
# Metrics persistence helpers
# --------------------------------------------------------------------------
def save_json(payload: dict, path) -> None:
    """Persist a dictionary as JSON, creating parent folders when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_metrics(metrics: dict, path=None) -> dict:
    """Save model metrics to the configured metrics file and return them."""
    target = Path(path) if path is not None else config.METRICS_FILE
    save_json(metrics, target)
    return metrics


def load_metrics(path=None) -> dict:
    """Load model metrics from the configured metrics file."""
    target = Path(path) if path is not None else config.METRICS_FILE
    return load_json(target) or {}


# --------------------------------------------------------------------------
# Experiment tracking helpers (MLflow preferred, JSON fallback)
# --------------------------------------------------------------------------
def log_experiment(
    model_name: str,
    params: dict,
    metrics: dict,
    duration_seconds: float,
) -> dict:
    """Log experiment metadata (model, params, scores, time) via MLflow or JSON."""
    import os

    record = {
        "model_name": str(model_name),
        "params": {str(k): v for k, v in (params or {}).items()},
        "metrics": {str(k): float(v) for k, v in (metrics or {}).items()},
        "duration_seconds": float(duration_seconds),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "pending",
    }

    try:
        import mlflow

        tracking_uri = os.environ.get(
            "MLFLOW_TRACKING_URI",
            f"file://{config.EXPERIMENTS_DIR / 'mlruns'}",
        )
        mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_name=f"tourism-package-prediction-{model_name}"):
            mlflow.log_params(record["params"])
            for metric_name, metric_value in record["metrics"].items():
                mlflow.log_metric(metric_name, metric_value)
            mlflow.log_param("model_name", model_name)
            record["status"] = "mlflow"
            record["run_id"] = mlflow.active_run().info.run_id
    except Exception:
        # Fallback: persist the experiment record as JSON.
        config.EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
        existing = load_json(config.EXPERIMENTS_FILE) or []
        record["status"] = "json"
        existing.append(record)
        save_json(existing, config.EXPERIMENTS_FILE)
        return record

    return record
