
import streamlit as st
import joblib
import numpy as np
import os

st.set_page_config(
    page_title="AI Solar Fault Detection",
    page_icon="☀️",
    layout="wide"
)

# Colourful dashboard design
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071b33, #123b50);
}
h1, h2, h3, p, label {
    color: white !important;
}
div[data-testid="stMetric"] {
    background: #173c55;
    padding: 18px;
    border-radius: 12px;
}
.stButton button {
    background: #00b894;
    color: white;
    border-radius: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Fault class definitions
fault_info = {
    0: ("Normal Operation", "Your panel is predicted to be operating normally."),
    1: ("Short Circuit", "A short circuit between two modules in a string."),
    2: ("Degradation", "Electrical resistance between two modules."),
    3: ("Open Circuit", "One panel string is disconnected from the inverter."),
    4: ("Shadowing", "One or more solar modules are affected by shade.")
}

# Load AI model
MODEL_PATH = "model/solar_fault_model.pkl"

st.title("☀️ AI-Based Solar Panel Fault Detection")
st.write("Smart monitoring and fault classification using Machine Learning")

if not os.path.exists(MODEL_PATH):
    st.error("AI model file not found.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Dashboard status
st.subheader("📊 Solar Panel Monitoring Dashboard")

c1, c2, c3 = st.columns(3)
c1.metric("System Status", "ONLINE")
c2.metric("AI Model", "LOADED")
c3.metric("Monitoring", "READY")

st.success("AI model connected successfully!")

# Input measurements
st.subheader("🔧 Enter Solar Panel Measurements")

col1, col2 = st.columns(2)

with col1:
    idc1 = st.number_input(
        "DC Current 1 (A)", min_value=0.0,
        value=7.6, format="%.3f"
    )
    idc2 = st.number_input(
        "DC Current 2 (A)", min_value=0.0,
        value=7.6, format="%.3f"
    )
    vdc1 = st.number_input(
        "DC Voltage 1 (V)", min_value=0.0,
        value=270.0, format="%.2f"
    )

with col2:
    vdc2 = st.number_input(
        "DC Voltage 2 (V)", min_value=0.0,
        value=270.0, format="%.2f"
    )
    irr = st.number_input(
        "Solar Irradiance (W/m²)", min_value=0.0,
        value=800.0
    )
    pvt = st.number_input(
        "Panel Temperature (°C)",
        value=43.0, format="%.2f"
    )

# Prediction
if st.button("🔍 CHECK SOLAR PANEL", type="primary"):

    input_data = np.array([[
        idc1, idc2, vdc1, vdc2, irr, pvt
    ]])

    try:
        prediction = int(model.predict(input_data)[0])
        fault_name, description = fault_info.get(
            prediction,
            ("Unknown Class", "No description available.")
        )

        st.divider()
        st.subheader("🤖 AI Prediction Result")

        if prediction == 0:
            st.success("✅ NORMAL OPERATION")
        else:
            st.error("⚠️ FAULT DETECTED")

        st.markdown(f"### {fault_name}")
        st.write(description)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            confidence = float(np.max(probabilities)) * 100

            st.metric("Prediction Confidence", f"{confidence:.2f}%")

            st.subheader("📈 Class-wise Prediction Results")

            for label, probability in zip(
                model.classes_, probabilities
            ):
                label = int(label)
                name = fault_info[label][0]
                percentage = float(probability) * 100

                st.write(f"**{name}: {percentage:.2f}%**")
                st.progress(float(probability))

        st.info(
            "This is an AI-generated prediction based on the "
            "entered measurements. Confirm faults with actual "
            "electrical inspection."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption("ECE Project | AI-Based Solar Panel Fault Detection")

