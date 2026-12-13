"""Streamlit web application for the Tourism Package Prediction project."""

import streamlit as st

try:
    from src import config, predict, utils
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config
    import predict
    import utils

st.set_page_config(
    page_title="Visit with Us | Wellness Tourism",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #f3f6fb;
        color: #17243b;
    }
    [data-testid="stHeader"] {
        background: rgba(243, 246, 251, 0.88);
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e4eaf3;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }
    .hero {
        padding: 2.5rem 2.7rem;
        margin-bottom: 1.5rem;
        color: #ffffff;
        background: linear-gradient(118deg, #10243e 0%, #174a68 60%, #168b83 100%);
        border-radius: 24px;
        box-shadow: 0 18px 42px rgba(21, 54, 78, 0.16);
    }
    .hero-eyebrow {
        margin: 0 0 0.8rem;
        color: #a7e8d8;
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.15em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: 0;
        color: #ffffff;
        font-size: clamp(2rem, 4vw, 3.2rem);
        line-height: 1.08;
        letter-spacing: -0.035em;
    }
    .hero-copy {
        max-width: 690px;
        margin: 1rem 0 0;
        color: #d7e6f1;
        font-size: 1.05rem;
        line-height: 1.7;
    }
    .section-heading {
        margin: 1.8rem 0 0.35rem;
        color: #17243b;
        font-size: 1.35rem;
        font-weight: 720;
    }
    .section-copy {
        margin: 0 0 1rem;
        color: #64748b;
    }
    .result-card {
        padding: 1.4rem 1.6rem;
        margin: 0.5rem 0 1rem;
        border: 1px solid #dce5ef;
        border-radius: 18px;
        background: #ffffff;
    }
    .result-card.likely {
        border-color: #9bd9c5;
        background: linear-gradient(120deg, #f1fbf6, #ffffff);
    }
    .result-card.unlikely {
        border-color: #d7e2ee;
        background: linear-gradient(120deg, #f6f8fc, #ffffff);
    }
    .result-kicker {
        margin: 0 0 0.35rem;
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .result-title {
        margin: 0;
        color: #17243b;
        font-size: 1.55rem;
        font-weight: 750;
    }
    .result-copy {
        margin: 0.5rem 0 0;
        color: #64748b;
        line-height: 1.55;
    }
    div.stButton > button {
        min-height: 3rem;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(100deg, #147d78, #1d9a83);
        color: #ffffff;
        font-weight: 700;
        box-shadow: 0 8px 18px rgba(20, 125, 120, 0.2);
        transition: transform 120ms ease, box-shadow 120ms ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        border: 0;
        box-shadow: 0 11px 22px rgba(20, 125, 120, 0.28);
        color: #ffffff;
    }
    div[data-testid="stMetric"] {
        padding: 1rem;
        border: 1px solid #e4eaf3;
        border-radius: 14px;
        background: #ffffff;
    }
    .footer {
        padding-top: 1rem;
        border-top: 1px solid #e1e8f0;
        color: #718096;
        font-size: 0.88rem;
    }
    @media (max-width: 640px) {
        .hero {
            padding: 1.7rem 1.4rem;
            border-radius: 18px;
        }
        .hero-copy {
            font-size: 0.98rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
        <p class="hero-eyebrow">Visit with Us · Travel intelligence</p>
        <h1>Find the travelers ready<br>for a wellness escape.</h1>
        <p class="hero-copy">
            Shape a customer profile and see how likely they are to choose our
            Wellness Tourism Package. Use the prediction to make every
            conversation more personal.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("## ✈️ Visit with Us")
st.sidebar.caption("Build a traveler profile to generate a purchase prediction.")

DISPLAY_LABELS = {
    "Age": "Traveler age",
    "CityTier": "City tier",
    "DurationOfPitch": "Pitch duration (minutes)",
    "NumberOfPersonVisiting": "People traveling",
    "NumberOfFollowups": "Previous follow-ups",
    "PreferredPropertyStar": "Preferred hotel rating",
    "NumberOfTrips": "Trips per year",
    "Passport": "Has a passport",
    "PitchSatisfactionScore": "Pitch satisfaction",
    "OwnCar": "Owns a car",
    "NumberOfChildrenVisiting": "Children traveling",
    "MonthlyIncome": "Monthly income",
    "TypeofContact": "Contact source",
    "Occupation": "Occupation",
    "Gender": "Gender",
    "ProductPitched": "Package presented",
    "MaritalStatus": "Marital status",
    "Designation": "Job designation",
}


@st.cache_resource
def load_trained_model():
    """Load (and cache) the best persisted model."""
    return predict.load_model()


model = load_trained_model()


def get_customer_inputs() -> dict:
    """Collect customer feature inputs from the Streamlit UI widgets."""
    inputs = {}

    with st.sidebar.expander("Traveler details", expanded=True):
        for column in config.NUMERIC_COLUMNS:
            bounds = config.NUMERIC_RANGES.get(
                column, {"min": 0.0, "max": 100.0, "step": 1.0}
            )
            minimum = float(bounds["min"])
            maximum = float(bounds["max"])
            step = float(bounds.get("step", 1.0))
            default_value = minimum + (maximum - minimum) / 2.0
            inputs[column] = float(
                st.number_input(
                    label=DISPLAY_LABELS.get(str(column), str(column)),
                    min_value=minimum,
                    max_value=maximum,
                    value=float(default_value),
                    step=step,
                )
            )

    with st.sidebar.expander("Travel preferences", expanded=True):
        for column, options in config.CATEGORICAL_OPTIONS.items():
            inputs[column] = st.selectbox(
                label=DISPLAY_LABELS.get(str(column), str(column)),
                options=list(options),
            )

    return inputs


def get_saved_metrics() -> dict:
    """Load persisted evaluation metrics if available."""
    return utils.load_metrics()


customer_inputs = get_customer_inputs()

st.markdown('<p class="section-heading">Your prediction</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="section-copy">Adjust the traveler details in the sidebar, then run the model.</p>',
    unsafe_allow_html=True,
)

if st.button("Predict purchase likelihood", type="primary", use_container_width=True):
    try:
        with st.spinner("Reading the traveler profile..."):
            result = predict.predict(customer_inputs, model=model)

        likely_to_purchase = result["prediction"] == 1
        prediction_label = (
            "Purchase likely" if likely_to_purchase else "Purchase less likely"
        )
        result_style = "likely" if likely_to_purchase else "unlikely"
        result_copy = (
            "This profile aligns with customers who may be interested in the package."
            if likely_to_purchase
            else "This profile may need a different offer or a more tailored conversation."
        )

        st.markdown(
            f"""
            <div class="result-card {result_style}">
                <p class="result-kicker">Model recommendation</p>
                <p class="result-title">{prediction_label}</p>
                <p class="result-copy">{result_copy}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        probability_column, explanation_column = st.columns([1, 1], gap="large")
        with probability_column:
            st.metric("Estimated purchase probability", f"{result['probability']:.1%}")
            st.progress(int(result["probability"] * 100))
        with explanation_column:
            st.info(
                "This estimate supports customer prioritization; it is not a guarantee "
                "of an individual customer's decision."
            )

        metrics = get_saved_metrics()
        if metrics:
            st.markdown(
                '<p class="section-heading">How the model performs</p>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="section-copy">Evaluation scores on the held-out test set.</p>',
                unsafe_allow_html=True,
            )
            metric_labels = (
                ("accuracy", "Accuracy"),
                ("precision", "Precision"),
                ("recall", "Recall"),
                ("f1", "F1 score"),
                ("roc_auc", "ROC-AUC"),
            )
            available_metrics = [
                (label, metrics[key])
                for key, label in metric_labels
                if key in metrics
            ]
            if available_metrics:
                metric_columns = st.columns(len(available_metrics))
                for column, (label, value) in zip(metric_columns, available_metrics):
                    column.metric(label, f"{value:.1%}")
    except Exception as error:  # pragma: no cover - UI error boundary
        st.error(f"Prediction failed: {error}")
else:
    st.info("Your prediction will appear here after you run the model.")

st.markdown(
    '<p class="footer">Visit with Us · Wellness Tourism Package Predictor</p>',
    unsafe_allow_html=True,
)
