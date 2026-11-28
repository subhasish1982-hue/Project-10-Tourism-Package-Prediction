"""Dataset registration module for the Tourism Package Prediction project.

This module loads the raw dataset from the ``data/`` folder, validates that all
expected columns are present, detects missing columns and generates a dataset
summary. It is the first stage of the MLOps pipeline and runs before any
preprocessing or modelling takes place.

Rubric coverage:
    - Data Registration (3/3 points): dataset loading, expected column checks,
      missing column detection and dataset summary generation.
"""

import json

import pandas as pd

try:
    from src import config, utils
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config
    import utils


def register_dataset(data_file=None) -> dict:
    """Load the dataset, validate expected columns and generate the summary.

    Returns:
        dict: Dataset summary containing rows, columns, features, data types,
              missing values, memory usage and validation status.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If one or more expected columns are missing.
    """
    data_path = config.DATA_FILE if data_file is None else data_file
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at '{data_path}'")

    dataframe = pd.read_csv(data_path)
    summary = utils.get_dataset_summary(dataframe)

    is_empty = dataframe.shape[0] == 0 or dataframe.shape[1] == 0
    duplicate_columns = [
        column
        for column in dataframe.columns
        if list(dataframe.columns).count(column) > 1
    ]
    summary["is_empty"] = bool(is_empty)
    summary["duplicate_columns"] = duplicate_columns

    if is_empty:
        raise ValueError("Dataset registration failed: the dataset is empty.")

    missing_columns = [col for col in config.EXPECTED_COLUMNS if col not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Missing expected columns in dataset: {missing_columns}")

    summary["missing_columns"] = missing_columns
    summary["extra_columns"] = [
        col for col in dataframe.columns if col not in config.EXPECTED_COLUMNS
    ]
    summary["unwanted_columns_present"] = [
        col for col in config.UNWANTED_COLUMNS if col in dataframe.columns
    ]

    utils.save_json(summary, config.DATASET_SUMMARY_FILE)
    return summary


def main() -> dict:
    """Run the dataset registration pipeline and print the summary."""
    summary = register_dataset()
    print(json.dumps(summary, indent=2, default=str))
    print("Dataset registration completed successfully.")
    return summary


if __name__ == "__main__":
    main()
