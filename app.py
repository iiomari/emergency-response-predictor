"""
Emergency Response Time Predictor - Streamlit demo.

Loads the Linear Regression pipeline exported by export_model.py (the same
model as Section 11 of Emergency_Response_Time_Prediction.ipynb) and predicts
Actual_Response_Time_min from user-entered incident conditions.

Run:
    streamlit run app.py
"""

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "response_time_model.joblib"
INFO_PATH = APP_DIR / "model" / "model_info.json"

st.set_page_config(
    page_title="Emergency Response Time Predictor",
    page_icon="🚑",
    layout="centered",
)

st.markdown(
    """
    <style>
    .result-card {
        border-radius: 14px;
        padding: 1.6rem 1.5rem;
        text-align: center;
        background: linear-gradient(135deg, #b91c1c 0%, #7f1d1d 100%);
        color: #ffffff;
        margin: 0.5rem 0 1rem 0;
    }
    .result-card .label {
        font-size: 0.95rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        opacity: 0.85;
    }
    .result-card .value {
        font-size: 3.4rem;
        font-weight: 700;
        line-height: 1.1;
        margin-top: 0.4rem;
    }
    .result-card .unit {
        font-size: 1.3rem;
        font-weight: 500;
        opacity: 0.9;
    }
    .result-card .range {
        font-size: 0.9rem;
        margin-top: 0.5rem;
        opacity: 0.85;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(INFO_PATH, encoding="utf-8") as f:
        info = json.load(f)
    return model, info


def build_input(values: dict, features: list) -> pd.DataFrame:
    """One-row DataFrame with the exact column names and order used in training."""
    row = dict(values)
    # Same label cleaning as notebook Section 3.2: strip spaces + lowercase.
    row["Weather"] = str(row["Weather"]).strip().lower()
    return pd.DataFrame([row], columns=features)


def validate(values: dict, info: dict) -> list:
    """Return a list of error messages (empty if the inputs are valid)."""
    errors = []

    hour = values["Hour"]
    if hour is None or not 0 <= hour <= 23 or int(hour) != hour:
        errors.append("Hour of Day must be a whole number between 0 and 23.")

    vis = values["Visibility_m"]
    if vis is not None and not math.isnan(vis) and vis < 0:
        errors.append("Visibility cannot be negative.")

    cong = values["Congestion_Index"]
    if cong is None or not 0 <= cong <= 100:
        errors.append("Congestion Index must be between 0 and 100.")

    for col in info["categorical_features"]:
        allowed = info["categories"][col]
        value = values[col]
        if col == "Weather":
            value = str(value).strip().lower()
        if value not in allowed:
            errors.append(f"{col.replace('_', ' ')} must be one of: {', '.join(allowed)}.")

    return errors


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("🚑 Emergency Response Time Predictor")
st.write(
    "Estimate how long emergency services will take to reach an accident, "
    "using a machine learning model trained on emergency response and "
    "traffic-related data."
)

# --------------------------------------------------------------------------
# Load the trained model
# --------------------------------------------------------------------------
if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error(
        "The trained model was not found. Run `python export_model.py` first "
        "(see README.md) to save the model from the project notebook."
    )
    st.stop()

try:
    model, info = load_model()
except Exception as exc:  # noqa: BLE001 - show any loading problem to the user
    st.error(f"The model could not be loaded: {exc}")
    st.stop()

cats = info["categories"]
ranges = info["numeric_ranges"]
vis_max = float(math.ceil(max(ranges["Visibility_m"]["max"], 20000.0)))

# --------------------------------------------------------------------------
# Input form
# --------------------------------------------------------------------------
st.subheader("Incident Information")

with st.form("incident_form"):
    col1, col2 = st.columns(2)

    with col1:
        area_type = st.selectbox("Area Type", cats["Area_Type"])
        road_type = st.selectbox("Road Type", cats["Road_Type"])
        dispatch_priority = st.selectbox("Dispatch Priority", cats["Dispatch_Priority"])
        weather = st.selectbox(
            "Weather",
            cats["Weather"],
            format_func=lambda w: w.capitalize(),
        )

    with col2:
        hour = st.slider("Hour of Day", min_value=0, max_value=23, value=8, step=1,
                         help="0 = midnight, 23 = 11 PM")
        congestion = st.slider("Congestion Index", min_value=0.0, max_value=100.0,
                               value=50.0, step=0.5,
                               help="0 = free-flowing traffic, 100 = maximum congestion")
        visibility = st.number_input(
            "Visibility (meters)",
            min_value=0.0,
            max_value=vis_max,
            value=round(ranges["Visibility_m"]["median"], 1),
            step=100.0,
        )
        visibility_unknown = st.checkbox(
            "Visibility unknown",
            help="If checked, the model fills visibility with the training median, "
                 "exactly as during training.",
        )

    submitted = st.form_submit_button(
        "Predict Response Time", type="primary", width="stretch"
    )

# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
if submitted:
    values = {
        "Hour": hour,
        "Area_Type": area_type,
        "Road_Type": road_type,
        "Weather": weather,
        "Visibility_m": float("nan") if visibility_unknown else visibility,
        "Congestion_Index": congestion,
        "Dispatch_Priority": dispatch_priority,
    }

    errors = validate(values, info)
    if errors:
        for err in errors:
            st.error(err)
    else:
        try:
            X_new = build_input(values, info["features"])
            prediction = float(model.predict(X_new)[0])
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
        else:
            mae = info["test_mae"]
            st.subheader("Result")
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="label">Predicted Emergency Response Time</div>
                    <div class="value">{prediction:.1f} <span class="unit">minutes</span></div>
                    <div class="range">Average model error on test data: ±{mae:.2f} minutes</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            typical = info["target_train"]["median"]
            diff = prediction - typical
            m1, m2 = st.columns(2)
            m1.metric(
                "Compared with a typical accident",
                f"{prediction:.1f} min",
                delta=f"{diff:+.1f} min vs median ({typical:.1f} min)",
                delta_color="inverse",
            )
            m2.metric(
                "Likely range (± test MAE)",
                f"{max(prediction - mae, 0):.1f} – {prediction + mae:.1f} min",
            )

            # Position of the prediction within the training response-time range
            t_min, t_max = info["target_train"]["min"], info["target_train"]["max"]
            position = min(max((prediction - t_min) / (t_max - t_min), 0.0), 1.0)
            st.progress(
                position,
                text=f"Position within training range ({t_min:.0f}–{t_max:.0f} minutes)",
            )

            if prediction < t_min or prediction > t_max:
                st.info(
                    "This prediction falls outside the range of response times seen "
                    "in the training data, so it should be treated with extra caution."
                )

            with st.expander("Input sent to the model"):
                shown = X_new.copy()
                if visibility_unknown:
                    shown["Visibility_m"] = "missing → training median"
                st.dataframe(shown, hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Additional information
# --------------------------------------------------------------------------
st.divider()
st.subheader("How the prediction works")
st.write(
    "The prediction is generated using a machine learning model trained on "
    "emergency response and traffic-related data."
)
st.markdown(
    f"""
- **Model:** {info['model']}, selected after comparing it with Decision Tree
  and Random Forest models on a chronological validation set.
- **Inputs:** {len(info['features'])} features available at dispatch time:
  hour, area type, road type, weather, visibility, congestion index and dispatch priority.
- **Preprocessing:** missing numeric values are filled with the training median;
  categorical values are one-hot encoded. These steps are part of the saved
  pipeline, so the app uses exactly the same transformations as training.
- **Performance:** test MAE of **{info['test_mae']:.2f} minutes**, compared with
  **{info['baseline_test_mae']:.2f} minutes** for a baseline that always predicts the
  training median ({info['train_rows']:,} training / {info['test_rows']:,} test accidents).
"""
)

st.warning(
    "This application is an academic demonstration based on synthetic data. "
    "Predictions are experimental and must not be used for real-world emergency "
    "response decisions.",
    icon="⚠️",
)
