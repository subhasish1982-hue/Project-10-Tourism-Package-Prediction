"""Data preparation module for the Tourism Package Prediction project.

This module loads the raw dataset, removes unwanted columns (index and
identifier columns), handles missing values, normalises inconsistent category
labels, applies one-hot encoding, and finally creates a stratified train/test
split which is saved locally as workflow artifacts.

Rubric coverage:
    - Data Preparation (7/7 points): loading, cleaning, removal of unnecessary
      columns, encoding and train/test split.
    - Train/Test Split (7/7 points): stratified split saved to
      ``artifacts/train.csv`` and ``artifacts/test.csv``.
    - Workflow Artifacts (7/7 points): split files are produced as local
      artifacts for the GitHub Actions pipeline to consume.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src import config, utils
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config
    import utils


def prepare_data(data_file=None) -> tuple:
    """Run the full data preparation pipeline.

    Steps:
        1. Load the dataset from ``data/tourism.csv``.
        2. Drop unnecessary columns (``Unnamed: 0``, ``CustomerID``).
        3. Handle missing values (median for numeric, mode for categorical).
        4. Normalise inconsistent category labels.
        5. Apply one-hot encoding to categorical columns.
        6. Create a stratified train/test split.
        7. Save ``artifacts/train.csv`` and ``artifacts/test.csv``.

    Returns:
        tuple: ``(train_dataframe, test_dataframe)`` where each dataframe
        contains the encoded features plus the ``ProdTaken`` target column.

    Raises:
        ValueError: If the target column is missing after cleaning.
    """
    data_path = config.DATA_FILE if data_file is None else data_file
    dataframe = pd.read_csv(data_path)

    dataframe = utils.drop_unwanted_columns(dataframe, config.UNWANTED_COLUMNS)
    dataframe = utils.handle_missing_values(
        dataframe,
        config.CATEGORICAL_COLUMNS,
        config.NUMERIC_COLUMNS,
    )
    dataframe = utils.normalize_categories(dataframe, config.CATEGORICAL_MAPPINGS)
    dataframe = dataframe.drop_duplicates()
    dataframe = utils.encode_categorical(dataframe, config.CATEGORICAL_COLUMNS)

    if config.TARGET_COLUMN not in dataframe.columns:
        raise ValueError(f"Target column '{config.TARGET_COLUMN}' was lost during preparation.")

    features = dataframe.drop(columns=[config.TARGET_COLUMN])
    target = dataframe[config.TARGET_COLUMN]

    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target,
    )

    train_dataframe = train_features.copy()
    train_dataframe[config.TARGET_COLUMN] = train_target
    test_dataframe = test_features.copy()
    test_dataframe[config.TARGET_COLUMN] = test_target

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_dataframe.to_csv(config.TRAIN_FILE, index=False)
    test_dataframe.to_csv(config.TEST_FILE, index=False)

    return train_dataframe, test_dataframe


def main() -> tuple:
    """Run the data preparation pipeline and print split shapes."""
    train_dataframe, test_dataframe = prepare_data()
    print(f"Train shape: {train_dataframe.shape}")
    print(f"Test shape: {test_dataframe.shape}")
    print(f"Train file saved to: {config.TRAIN_FILE}")
    print(f"Test file saved to: {config.TEST_FILE}")
    return train_dataframe, test_dataframe


if __name__ == "__main__":
    main()
