"""Central configuration for the Tourism Package Prediction MLOps project.

All file system paths, column definitions, preprocessing rules and
hyperparameters used across the project (registration, preparation, training,
evaluation, deployment) are centralised here so that every module remains
consistent and reproducible.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Project root (two levels above this file -> <project-root>/src/config.py)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
DATA_FILE = DATA_DIR / "tourism.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TRAIN_FILE = ARTIFACTS_DIR / "train.csv"
TEST_FILE = ARTIFACTS_DIR / "test.csv"
DATASET_SUMMARY_FILE = ARTIFACTS_DIR / "dataset_summary.json"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
METRICS_FILE = MODELS_DIR / "metrics.json"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
EXPERIMENTS_FILE = EXPERIMENTS_DIR / "experiment_runs.json"
MLFLOW_TRACKING_DIR = EXPERIMENTS_DIR / "mlruns"

# --------------------------------------------------------------------------
# Train / test split configuration
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "ProdTaken"

# --------------------------------------------------------------------------
# Column handling
# --------------------------------------------------------------------------
# Columns that are not predictive and therefore must be removed during
# data preparation (auto generated index column + purely unique identifier).
UNWANTED_COLUMNS = [
    "Unnamed: 0",  # auto-generated row index -> not a real feature
    "CustomerID",  # unique identifier -> not predictive for propensity
]

# Categorical features that require one-hot encoding.
CATEGORICAL_COLUMNS = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation",
]

# Numeric features used by the model.
NUMERIC_COLUMNS = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome",
]

# Explicit cleaning rules for inconsistent category labels.
CATEGORICAL_MAPPINGS = {
    "Gender": {"Fe Male": "Female"},  # data quality fix
    "Occupation": {"Free Lancer": "Freelancer"},  # data quality fix
}

# User friendly options used by the Streamlit deployment app.
CATEGORICAL_OPTIONS = {
    "TypeofContact": ["Company Invited", "Self Enquiry"],
    "Occupation": ["Salaried", "Small Business", "Large Business", "Freelancer"],
    "Gender": ["Male", "Female"],
    "ProductPitched": ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"],
    "MaritalStatus": ["Single", "Married", "Divorced", "Unmarried"],
    "Designation": ["Executive", "Manager", "Senior Manager", "AVP", "VP"],
}

# Allowed numeric ranges for the Streamlit deployment app.
NUMERIC_RANGES = {
    "Age": {"min": 18.0, "max": 80.0, "step": 1.0},
    "CityTier": {"min": 1.0, "max": 3.0, "step": 1.0},
    "DurationOfPitch": {"min": 0.0, "max": 30.0, "step": 0.5},
    "NumberOfPersonVisiting": {"min": 1.0, "max": 10.0, "step": 1.0},
    "NumberOfFollowups": {"min": 0.0, "max": 20.0, "step": 1.0},
    "PreferredPropertyStar": {"min": 1.0, "max": 5.0, "step": 1.0},
    "NumberOfTrips": {"min": 0.0, "max": 20.0, "step": 1.0},
    "Passport": {"min": 0.0, "max": 1.0, "step": 1.0},
    "PitchSatisfactionScore": {"min": 1.0, "max": 5.0, "step": 1.0},
    "OwnCar": {"min": 0.0, "max": 1.0, "step": 1.0},
    "NumberOfChildrenVisiting": {"min": 0.0, "max": 10.0, "step": 1.0},
    "MonthlyIncome": {"min": 0.0, "max": 100000.0, "step": 100.0},
}

# Columns that must exist in the raw dataset for the project to be valid.
EXPECTED_COLUMNS = [
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
]

# --------------------------------------------------------------------------
# Model building / hyperparameter tuning configuration
# --------------------------------------------------------------------------
CLASSIFIER_TYPE = "XGBoost"  # preferred model; "RandomForest" is the fallback

MODELING_PARAMS = {
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "random_state": [RANDOM_STATE],
        "eval_metric": ["logloss"],
    },
    "RandomForest": {
        "n_estimators": [100, 200],
        "max_depth": [3, None],
        "min_samples_split": [2, 5],
        "random_state": [RANDOM_STATE],
        "n_jobs": [-1],
    },
    "DecisionTree": {
        "max_depth": [3, None],
        "min_samples_split": [2, 5],
        "random_state": [RANDOM_STATE],
    },
    "AdaBoost": {
        "n_estimators": [50, 100],
        "learning_rate": [0.5, 1.0],
        "random_state": [RANDOM_STATE],
    },
    "GradientBoosting": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
        "random_state": [RANDOM_STATE],
    },
    "Bagging": {
        "n_estimators": [50, 100],
        "max_samples": [0.8, 1.0],
        "random_state": [RANDOM_STATE],
    },
    "XGBoostRegressor": {
        "n_estimators": [100, 200],
        "max_depth": [3, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "random_state": [RANDOM_STATE],
    },
    "RandomForestRegressor": {
        "n_estimators": [100, 200],
        "max_depth": [3, None],
        "random_state": [RANDOM_STATE],
    },
}

TUNING_CV_FOLDS = 3
TUNING_SCORING = "roc_auc"  # ROC-AUC suits the imbalanced purchase problem
TUNING_SCORING_BY_PROBLEM = {
    "classification": "roc_auc",
    "regression": "r2",
}

# --------------------------------------------------------------------------
# Deployment configuration
# --------------------------------------------------------------------------
MODEL_PATH_FOR_APP = BEST_MODEL_PATH
METRICS_PATH_FOR_APP = METRICS_FILE
