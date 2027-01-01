
import streamlit as st
import joblib
import numpy as np
import os

# Page configuration
st.set_page_config(
    page_title="AI Solar Fault Detection",
    page_icon="☀️",
    layout="wide"
)

# Load trained AI model
MODEL_PATH = "model/solar_fault_model.pkl"

st.title("☀️ AI-Based Solar Panel Fault Detection")

st.write(
    "Welcome to the Solar Panel Monitoring "
    "and Fault Detection System"
)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Dashboard
st.subheader("Solar Panel Monitoring Dashboard")

col1, col2, col3 = st.columns(3)

col1.metric("System Status", "Online")
col2.metric("AI Model", "Loaded")
col3.metric("Monitoring", "Ready")

st.success("AI model connected successfully!")

# Input parameters
st.subheader("Enter Solar Panel Parameters")

st.info(
    "Enter all six measurements used during model training."
)

idc1 = st.number_input(
    "DC Current 1 (idc1)",
    min_value=0.0,
    value=0.06,
    format="%.4f"
)

idc2 = st.number_input(
    "DC Current 2 (idc2)",
    min_value=0.0,
    value=0.007,
    format="%.4f"
)

vdc1 = st.number_input(
    "DC Voltage 1 (vdc1)",
    min_value=0.0,
    value=0.71,
    format="%.4f"
)

vdc2 = st.number_input(
    "DC Voltage 2 (vdc2)",
    min_value=0.0,
    value=0.70,
    format="%.4f"
)

irr = st.number_input(
    "Solar Irradiance (W/m²)",
    min_value=0.0,
    value=800.0
)

pvt = st.number_input(
    "PVT (Dataset Measurement)",
    value=2.38,
    format="%.4f"
)

# Prediction button
if st.button("Check Solar Panel", type="primary"):

    input_data = np.array([[
        idc1,
        idc2,
        vdc1,
        vdc2,
        irr,
        pvt
    ]])

    try:
        prediction = model.predict(input_data)[0]

        st.subheader("AI Prediction Result")

        st.write(f"Predicted fault class: **{prediction}**")

        # Display confidence if available
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            confidence = np.max(probabilities) * 100

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.write("Class-wise prediction probabilities:")

            for label, probability in zip(
                model.classes_, probabilities
            ):
                st.write(
                    f"Class {label}: {probability * 100:.2f}%"
                )

        st.success("AI prediction completed successfully!")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()

st.caption(
    "AI-Based Solar Panel Fault Detection System | ECE Project"
)
