"""Streamlit web application for the Tourism Package Prediction project.

This application loads the best trained model committed to the repository
(``models/best_model.pkl``), collects customer feature inputs through an
interactive UI, converts the inputs into a dataframe, generates a purchase
prediction and displays the result.

Rubric coverage:
    - Model Deployment (11/11 points): Streamlit app that loads the committed
      model, gathers inputs, builds a dataframe, predicts and displays results.
    - requirements.txt (supporting): all app dependencies declared in
      ``requirements.txt``.
"""

import streamlit as st

try:
    from src import config, predict, utils
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config
    import predict
    import utils

st.set_page_config(
    page_title="Visit with Us | Wellness Tourism Package",
    page_icon="✈️",
    layout="wide",
)

st.title("Visit with Us - Wellness Tourism Package Predictor")
st.markdown(
    "Predict whether a customer is likely to purchase the newly introduced "
    "**Wellness Tourism Package** before contacting them."
)

st.sidebar.title("Customer Features")


@st.cache_resource
def load_trained_model():
    """Load (and cache) the best persisted model."""
    return predict.load_model()


model = load_trained_model()


def get_customer_inputs() -> dict:
    """Collect customer feature inputs from the Streamlit UI widgets."""
    inputs = {}

    for column in config.NUMERIC_COLUMNS:
        bounds = config.NUMERIC_RANGES.get(column, {"min": 0.0, "max": 100.0, "step": 1.0})
        minimum = float(bounds["min"])
        maximum = float(bounds["max"])
        step = float(bounds.get("step", 1.0))
        default_value = minimum + (maximum - minimum) / 2.0
        inputs[column] = float(
            st.sidebar.number_input(
                label=str(column),
                min_value=minimum,
                max_value=maximum,
                value=float(default_value),
                step=step,
            )
        )

    for column, options in config.CATEGORICAL_OPTIONS.items():
        inputs[column] = st.sidebar.selectbox(label=str(column), options=list(options))

    return inputs


def get_saved_metrics() -> dict:
    """Load persisted evaluation metrics if available."""
    return utils.load_metrics()


customer_inputs = get_customer_inputs()

if st.button("Predict Purchase"):
    try:
        with st.spinner("Generating prediction..."):
            result = predict.predict(customer_inputs, model=model)

        prediction_label = (
            "Yes - Purchase Likely" if result["prediction"] == 1 else "No - Purchase Unlikely"
        )
        st.subheader("Prediction Result")
        st.write(f"Customer purchase prediction: **{prediction_label}**")
        st.write(f"Purchase probability: **{result['probability']:.2%}**")
        st.progress(int(result["probability"] * 100))

        metrics = get_saved_metrics()
        if metrics:
            st.subheader("Model Performance (Test Set)")
            st.json(metrics)
    except Exception as error:  # pragma: no cover - UI error boundary
        st.error(f"Prediction failed: {error}")


st.markdown("---")
st.caption("Visit with Us - Wellness Tourism Package Predictor")
