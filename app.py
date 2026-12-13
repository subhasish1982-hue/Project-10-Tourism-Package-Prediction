"""Streamlit web application for the Tourism Package Prediction project."""

import streamlit as st

try:
    from src import config, predict, utils
except ImportError:  # pragma: no cover - fallback when executed as a plain script
    import config
    import predict
    import utils

THEMES = {
    "Light": {
        "page-bg": "#f3f6fb",
        "surface": "#ffffff",
        "surface-alt": "#eef3f8",
        "text": "#17243b",
        "muted": "#5b6b80",
        "border": "#dce5ef",
        "accent": "#147d78",
        "accent-end": "#126f65",
        "hero-start": "#10243e",
        "hero-middle": "#174a68",
        "hero-end": "#08766f",
        "hero-eyebrow": "#e9fff7",
        "hero-copy": "#f3fbff",
        "likely-bg": "#f1fbf6",
        "likely-border": "#9bd9c5",
        "unlikely-bg": "#f6f8fc",
        "button-shadow": "rgba(20, 125, 120, 0.22)",
    },
    "Dark": {
        "page-bg": "#101827",
        "surface": "#182437",
        "surface-alt": "#223149",
        "text": "#f1f5fb",
        "muted": "#a6b4c8",
        "border": "#34445d",
        "accent": "#08756b",
        "accent-end": "#0b675c",
        "hero-start": "#111b30",
        "hero-middle": "#183b58",
        "hero-end": "#126b68",
        "hero-eyebrow": "#e1fff6",
        "hero-copy": "#f3fbff",
        "likely-bg": "#17352f",
        "likely-border": "#327c69",
        "unlikely-bg": "#202d40",
        "button-shadow": "rgba(49, 168, 143, 0.24)",
    },
    "Ocean": {
        "page-bg": "#edf7fb",
        "surface": "#ffffff",
        "surface-alt": "#e2f1f7",
        "text": "#123047",
        "muted": "#527084",
        "border": "#c8e0eb",
        "accent": "#087eae",
        "accent-end": "#087a89",
        "hero-start": "#0b2943",
        "hero-middle": "#075b83",
        "hero-end": "#08717a",
        "hero-eyebrow": "#e5fcff",
        "hero-copy": "#f3fbff",
        "likely-bg": "#e9f8f2",
        "likely-border": "#9bd9c5",
        "unlikely-bg": "#edf6fa",
        "button-shadow": "rgba(8, 126, 174, 0.22)",
    },
    "Forest": {
        "page-bg": "#f0f5ef",
        "surface": "#ffffff",
        "surface-alt": "#e8f0e5",
        "text": "#20392d",
        "muted": "#5c7062",
        "border": "#d1dfd0",
        "accent": "#39734c",
        "accent-end": "#3d7745",
        "hero-start": "#1b3429",
        "hero-middle": "#315c3d",
        "hero-end": "#426f3c",
        "hero-eyebrow": "#f0ffe9",
        "hero-copy": "#f3fbff",
        "likely-bg": "#edf7eb",
        "likely-border": "#b2d8a8",
        "unlikely-bg": "#f3f6f0",
        "button-shadow": "rgba(57, 115, 76, 0.22)",
    },
    "Sunset": {
        "page-bg": "#fff5ef",
        "surface": "#ffffff",
        "surface-alt": "#fff0e7",
        "text": "#422a35",
        "muted": "#806b72",
        "border": "#f0d7cc",
        "accent": "#a95143",
        "accent-end": "#a9473e",
        "hero-start": "#442b46",
        "hero-middle": "#914d59",
        "hero-end": "#a95143",
        "hero-eyebrow": "#fff4e3",
        "hero-copy": "#fff8f1",
        "likely-bg": "#f0f8ed",
        "likely-border": "#b8d7a8",
        "unlikely-bg": "#fff2eb",
        "button-shadow": "rgba(191, 90, 85, 0.22)",
    },
}

THEME_ICONS = {
    "Light": "☀️",
    "Dark": "🌙",
    "Ocean": "🌊",
    "Forest": "🌲",
    "Sunset": "🌅",
}

st.set_page_config(
    page_title="Visit with Us | Wellness Tourism",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.markdown("## ✈️ Visit with Us")
st.sidebar.caption("Build a traveler profile to generate a purchase prediction.")
selected_theme = st.sidebar.selectbox(
    "App theme",
    options=list(THEMES),
    format_func=lambda theme: f"{THEME_ICONS[theme]} {theme}",
    key="app_theme",
)
theme_variables = "\n".join(
    f"    --{name}: {value};" for name, value in THEMES[selected_theme].items()
)

st.markdown(
    """
    <style>
    :root {
/*THEME_VARIABLES*/
    }
    .stApp,
    [data-testid="stAppViewContainer"] {
        background: var(--page-bg);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: var(--page-bg);
    }
    [data-testid="stSidebar"] {
        background: var(--surface);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }
    [data-testid="stMarkdownContainer"] {
        color: var(--text);
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3 {
        color: var(--text);
    }
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label p {
        color: var(--text);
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
        background: linear-gradient(
            118deg,
            var(--hero-start) 0%,
            var(--hero-middle) 60%,
            var(--hero-end) 100%
        );
        border-radius: 24px;
        box-shadow: 0 18px 42px rgba(21, 54, 78, 0.18);
    }
    .hero-eyebrow {
        margin: 0 0 0.8rem;
        color: var(--hero-eyebrow);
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
        color: var(--hero-copy);
        font-size: 1.05rem;
        line-height: 1.7;
    }
    .section-heading {
        margin: 1.8rem 0 0.35rem;
        color: var(--text);
        font-size: 1.35rem;
        font-weight: 720;
    }
    .section-copy {
        margin: 0 0 1rem;
        color: var(--muted);
    }
    .result-card {
        padding: 1.4rem 1.6rem;
        margin: 0.5rem 0 1rem;
        border: 1px solid var(--border);
        border-radius: 18px;
        background: var(--surface);
    }
    .result-card.likely {
        border-color: var(--likely-border);
        background: linear-gradient(120deg, var(--likely-bg), var(--surface));
    }
    .result-card.unlikely {
        border-color: var(--border);
        background: linear-gradient(120deg, var(--unlikely-bg), var(--surface));
    }
    .result-kicker {
        margin: 0 0 0.35rem;
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .result-title {
        margin: 0;
        color: var(--text);
        font-size: 1.55rem;
        font-weight: 750;
    }
    .result-copy {
        margin: 0.5rem 0 0;
        color: var(--muted);
        line-height: 1.55;
    }
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] input,
    [data-baseweb="select"] > div {
        border-color: var(--border);
        background-color: var(--surface-alt);
        color: var(--text);
    }
    [data-testid="stSelectbox"] [role="group"] {
        border-color: var(--border);
        background-color: var(--surface-alt);
        color: var(--text);
    }
    [data-testid="stNumberInput"] button {
        border-color: var(--border);
        background-color: var(--surface-alt);
        color: var(--text);
    }
    [data-testid="stExpander"] {
        border-color: var(--border);
        background: var(--surface);
    }
    [data-testid="stExpander"] details > summary {
        background: var(--surface-alt);
        color: var(--text);
    }
    [data-testid="stExpander"] details > summary p {
        color: var(--text);
    }
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: var(--surface);
        color: var(--text);
    }
    [data-testid="stAlert"] {
        border-color: var(--border);
        background: var(--surface-alt);
        color: var(--text);
    }
    [data-testid="stAlert"] > div {
        border-color: var(--border);
        background: var(--surface-alt);
        color: var(--text);
    }
    [data-testid="stAlert"] p {
        color: var(--text);
    }
    [data-baseweb="popover"],
    [role="listbox"] {
        border-color: var(--border);
        background: var(--surface);
        color: var(--text);
    }
    [role="option"] {
        color: var(--text);
    }
    div.stButton > button {
        min-height: 3rem;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(100deg, var(--accent), var(--accent-end));
        color: #ffffff;
        font-weight: 700;
        box-shadow: 0 8px 18px var(--button-shadow);
        transition: transform 120ms ease, box-shadow 120ms ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        border: 0;
        box-shadow: 0 11px 22px var(--button-shadow);
        color: #ffffff;
    }
    div[data-testid="stMetric"] {
        padding: 1rem;
        border: 1px solid var(--border);
        border-radius: 14px;
        background: var(--surface);
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stCheckbox"] label,
    [data-testid="stRadio"] label {
        color: var(--text);
    }
    .footer {
        padding-top: 1rem;
        border-top: 1px solid var(--border);
        color: var(--muted);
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
    """.replace("/*THEME_VARIABLES*/", theme_variables),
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
