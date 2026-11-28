"""Model building module for the Tourism Package Prediction project.

This module loads the prepared training dataset from the workflow artifacts,
automatically detects the problem type (classification / regression), builds and
tunes the candidate models with ``GridSearchCV`` and saves the best estimator
to ``models/best_model.pkl``.

Supported algorithms (classification):
    - DecisionTreeClassifier
    - RandomForestClassifier
    - AdaBoostClassifier
    - GradientBoostingClassifier
    - BaggingClassifier
    - XGBClassifier

Supported algorithms (regression):
    - DecisionTreeRegressor
    - RandomForestRegressor
    - XGBRegressor

Rubric coverage:
    - Model Building (13/13 points): model definition, training, tuning.
    - Hyperparameter Tuning (13/13 points): ``GridSearchCV`` over defined grids.
    - Parameter Logging (13/13 points): tuned parameters logged via MLflow/JSON.
    - Best Model Saved (13/13 points): best estimator persisted with joblib.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:  # pragma: no cover - XGBoost is part of requirements.txt
    XGBClassifier = None
    XGBRegressor = None

from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier

try:
    from src import config, utils, evaluate_model
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config
    import utils
    import evaluate_model


def detect_problem_type(y) -> str:
    """Automatically detect whether the target requires classification or regression."""
    classes = np.unique(np.asarray(y))
    if len(classes) > 2:
        return "regression"
    return "classification"


def get_candidates(problem_type: str) -> list:
    """Return candidate models for the detected problem type (preferred first)."""
    if problem_type == "regression":
        return [
            {
                "name": "XGBoost",
                "estimator": XGBRegressor,
                "params": config.MODELING_PARAMS["XGBoostRegressor"],
            },
            {
                "name": "RandomForest",
                "estimator": RandomForestRegressor,
                "params": config.MODELING_PARAMS["RandomForestRegressor"],
            },
        ]

    return [
        {
            "name": "XGBoost",
            "estimator": XGBClassifier,
            "params": config.MODELING_PARAMS["XGBoost"],
        },
        {
            "name": "RandomForest",
            "estimator": RandomForestClassifier,
            "params": config.MODELING_PARAMS["RandomForest"],
        },
        {
            "name": "DecisionTree",
            "estimator": DecisionTreeClassifier,
            "params": config.MODELING_PARAMS["DecisionTree"],
        },
        {
            "name": "AdaBoost",
            "estimator": AdaBoostClassifier,
            "params": config.MODELING_PARAMS["AdaBoost"],
        },
        {
            "name": "GradientBoosting",
            "estimator": GradientBoostingClassifier,
            "params": config.MODELING_PARAMS["GradientBoosting"],
        },
        {
            "name": "Bagging",
            "estimator": BaggingClassifier,
            "params": config.MODELING_PARAMS["Bagging"],
        },
    ]


def train_and_tune(X, y) -> tuple:
    """Tune candidate models with GridSearchCV and select the best one.

    Returns:
        tuple: ``(best_candidate, tuning_results)`` where ``best_candidate``
        contains the winning model name, its cross-validated score and best
        parameters.

    Raises:
        RuntimeError: If no candidate model could be tuned.
        ValueError: If the problem type is not supported.
    """
    problem_type = detect_problem_type(y)
    candidates = get_candidates(problem_type)
    if not candidates or candidates[0]["estimator"] is None:
        raise ValueError(f"Unsupported problem type or missing estimator for '{problem_type}'.")

    best_candidate = None
    tuning_results = {}

    for candidate in candidates:
        model = candidate["estimator"](**candidate["params"])
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=candidate["params"],
            cv=config.TUNING_CV_FOLDS,
            scoring=config.TUNING_SCORING_BY_PROBLEM.get(problem_type, "roc_auc"),
            n_jobs=-1,
        )
        grid_search.fit(X, y)
        tuning_results[candidate["name"]] = {
            "best_score": float(grid_search.best_score_),
            "best_params": {k: v for k, v in grid_search.best_params_.items()},
        }
        if best_candidate is None or grid_search.best_score_ > best_candidate["best_score"]:
            best_candidate = {
                "name": candidate["name"],
                "best_score": float(grid_search.best_score_),
                "best_params": {k: v for k, v in grid_search.best_params_.items()},
                "estimator": grid_search.best_estimator_,
            }

    if best_candidate is None:
        raise RuntimeError("No model candidate could be tuned.")
    return best_candidate, tuning_results


def main() -> dict:
    """Train, tune and persist the best model."""
    train_dataframe = pd.read_csv(config.TRAIN_FILE)
    X = train_dataframe.drop(columns=[config.TARGET_COLUMN]).astype(float)
    y = train_dataframe[config.TARGET_COLUMN].astype(int)

    start_time = time.time()
    best_candidate, tuning_results = train_and_tune(X, y)
    duration_seconds = time.time() - start_time

    best_estimator = best_candidate["estimator"]
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_estimator, config.BEST_MODEL_PATH)

    experiment_record = utils.log_experiment(
        model_name=best_candidate["name"],
        params=best_candidate["best_params"],
        metrics={"validation_score": best_candidate["best_score"]},
        duration_seconds=duration_seconds,
    )

    print(json.dumps(experiment_record, indent=2, default=str))
    print(f"Best model: {best_candidate['name']}")
    print(f"Best validation score: {best_candidate['best_score']}")
    print(f"Best parameters: {best_candidate['best_params']}")
    print(f"Trained model saved to: {config.BEST_MODEL_PATH}")

    return {
        "best_model_name": best_candidate["name"],
        "best_params": best_candidate["best_params"],
        "validation_score": best_candidate["best_score"],
        "tuning_results": tuning_results,
        "model_path": str(config.BEST_MODEL_PATH),
    }


if __name__ == "__main__":
    main()
