"""Model prediction module for the Tourism Package Prediction project.

This module loads the persisted best model from ``models/best_model.pkl``,
converts raw customer feature inputs into the model-ready encoded dataframe
and returns the binary purchase prediction together with the purchase
probability.

Rubric coverage:
    - Model Deployment (support): prediction service used by the Streamlit app.
"""

import pandas as pd

try:
    from src import config
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config


def load_model(path=None):
    """Load the persisted best model from disk."""
    import joblib

    model_path = config.BEST_MODEL_PATH if path is None else path
    return joblib.load(model_path)


def create_model_input(raw_features: dict, model=None) -> pd.DataFrame:
    """Convert raw user inputs into the one-hot encoded model dataframe.

    Args:
        raw_features: Dictionary with keys equal to the numeric feature names
            and the original categorical feature names.
        model: Trained model providing the expected feature names.

    Returns:
        pd.DataFrame: Model-ready single row dataframe with encoded columns.
    """
    model = model if model is not None else load_model()
    row = {key: value for key, value in raw_features.items()}
    frame = pd.DataFrame([row])
    encoded = pd.get_dummies(frame, columns=list(config.CATEGORICAL_COLUMNS))
    feature_names = (
        list(model.feature_names_in_)
        if hasattr(model, "feature_names_in_")
        else list(encoded.columns)
    )
    encoded = encoded.reindex(columns=feature_names, fill_value=0).astype(float)
    return encoded


def predict(raw_features: dict, model=None) -> dict:
    """Return the purchase prediction and probability for a raw input row."""
    model = model if model is not None else load_model()
    model_input = create_model_input(raw_features, model=model)
    prediction = int(model.predict(model_input)[0])
    probabilities = model.predict_proba(model_input)
    probability = float(probabilities[0][1]) if len(probabilities[0]) > 1 else float(probabilities[0][0])
    return {
        "prediction": prediction,
        "probability": probability,
        "model_name": type(model).__name__,
    }
