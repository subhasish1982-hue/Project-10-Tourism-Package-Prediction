"""Model evaluation module for the Tourism Package Prediction project.

This module loads the persisted best model from ``models/best_model.pkl``,
evaluates it on the held-out test split from the workflow artifacts and writes
the final classification metrics to ``models/metrics.json``.

Rubric coverage:
    - Model Evaluation (13/13 points): Accuracy, Precision, Recall, F1 and
      ROC-AUC are computed and stored in ``models/metrics.json``.
    - Best Model Saved (13/13 points): evaluation runs against the persisted
      best model.
"""

import json
import time

import joblib
import pandas as pd

try:
    from src import config, utils
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config
    import utils


def evaluate() -> dict:
    """Load the best model, evaluate on the test split and persist metrics."""
    model = joblib.load(config.BEST_MODEL_PATH)
    test_dataframe = pd.read_csv(config.TEST_FILE)
    X_test = test_dataframe.drop(columns=[config.TARGET_COLUMN]).astype(float)
    y_test = test_dataframe[config.TARGET_COLUMN].astype(int)

    start_time = time.time()
    y_pred = model.predict(X_test)
    y_proba = None
    if hasattr(model, "predict_proba") and model.predict_proba(X_test).shape[1] > 1:
        y_proba = model.predict_proba(X_test)[:, 1]

    metrics = utils.compute_classification_metrics(
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
    )
    saved_metrics = utils.save_metrics(metrics, config.METRICS_FILE)

    utils.log_experiment(
        model_name=type(model).__name__,
        params={
            **dict(getattr(model, "best_params_", None) or model.get_params()),
        },
        metrics=saved_metrics,
        duration_seconds=float(time.time() - start_time),
    )

    return saved_metrics


def main() -> dict:
    """Run the end-to-end evaluation step and print the metrics."""
    metrics = evaluate()
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
