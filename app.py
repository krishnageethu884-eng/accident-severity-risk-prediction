import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Accident Severity Risk Predictor",
    page_icon="🚦",
    layout="centered"
)

# ---------------- Load Model Artifacts ----------------
model = joblib.load("uk_accident_model.pkl")
scaler = joblib.load("scaler.pkl")
le_target = joblib.load("target_encoder.pkl")
feature_encoders = joblib.load("feature_encoders.pkl")

# ---------------- UI Header ----------------
st.title("🚦 Accident Severity Risk Prediction")
st.markdown(
    """
    This application estimates **road accident severity risk**
    using a machine learning model trained on real-world accident data.
    
    ⚠️ Predictions are **probabilistic**, not deterministic.
    """
)

st.markdown("---")

# ---------------- Input Section ----------------
st.subheader("🛣️ Road & Environmental Conditions")

col1, col2 = st.columns(2)

with col1:
    speed_limit = st.slider("Speed Limit (mph)", 20, 70, 30)
    num_vehicles = st.slider("Number of Vehicles Involved", 1, 6, 2)
    light = st.selectbox(
        "Light Conditions",
        feature_encoders["Light_Conditions"].classes_
    )

with col2:
    weather = st.selectbox(
        "Weather Conditions",
        feature_encoders["Weather_Conditions"].classes_
    )
    road_surface = st.selectbox(
        "Road Surface Conditions",
        feature_encoders["Road_Surface_Conditions"].classes_
    )
    junction = st.selectbox(
        "Junction Control",
        feature_encoders["Junction_Control"].classes_
    )

st.markdown("---")

# ---------------- Build Input ----------------
input_df = pd.DataFrame([{
    "Speed_limit": speed_limit,
    "Number_of_Vehicles": num_vehicles,
    "Light_Conditions": feature_encoders["Light_Conditions"].transform([light])[0],
    "Weather_Conditions": feature_encoders["Weather_Conditions"].transform([weather])[0],
    "Road_Surface_Conditions": feature_encoders["Road_Surface_Conditions"].transform([road_surface])[0],
    "Junction_Control": feature_encoders["Junction_Control"].transform([junction])[0],
}])

input_scaled = scaler.transform(input_df)

# ---------------- Prediction ----------------
if st.button("🔍 Assess Accident Severity Risk"):
    proba = model.predict_proba(input_scaled)[0]
    labels = le_target.classes_

    fatal_p = proba[list(labels).index("Fatal")]
    serious_p = proba[list(labels).index("Serious")]
    slight_p = proba[list(labels).index("Slight")]

    st.subheader("📊 Severity Risk Distribution")

    st.bar_chart({
        "Fatal": fatal_p * 100,
        "Serious": serious_p * 100,
        "Slight": slight_p * 100
    })

    # ---------------- Risk Interpretation ----------------
    st.subheader("🚨 Risk Assessment")

    if fatal_p > 0.15:
        st.error("🔴 **High Risk** — Potential *Fatal* Severity")
    elif serious_p > 0.30:
        st.warning("🟠 **Moderate Risk** — Potential *Serious* Severity")
    else:
        st.success("🟢 **Low Risk** — Likely *Slight* Severity")

    st.markdown("**Detailed Probabilities (%)**")
    st.json({
        "Fatal": round(fatal_p * 100, 2),
        "Serious": round(serious_p * 100, 2),
        "Slight": round(slight_p * 100, 2)
    })

    st.caption(
        "ℹ️ Severity is estimated using probability distributions due to "
        "real-world uncertainty and class imbalance."
    )