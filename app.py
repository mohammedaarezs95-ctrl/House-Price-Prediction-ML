"""Streamlit interface for the House Price Prediction model."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "house_price_model.joblib"

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction")
st.write("Enter district-level housing information to estimate its median house value.")
st.info("Educational demonstration using historical California district data. This is not an Indian property valuation tool.")

if not MODEL_PATH.exists():
    st.warning("The trained model is not available yet. Run `python train_model.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("prediction_form"):
    st.subheader("Enter housing details")
    c1, c2 = st.columns(2)
    with c1:
        medinc = st.number_input("Median income (in $10,000)", min_value=0.0, max_value=20.0, value=3.5, step=0.1)
        houseage = st.number_input("Median house age (years)", min_value=1.0, max_value=60.0, value=25.0, step=1.0)
        averooms = st.number_input("Average rooms per household", min_value=0.5, max_value=20.0, value=5.0, step=0.1)
        avebedrms = st.number_input("Average bedrooms per household", min_value=0.2, max_value=10.0, value=1.0, step=0.1)
    with c2:
        population = st.number_input("District population", min_value=1.0, max_value=50000.0, value=1000.0, step=10.0)
        aveoccup = st.number_input("Average household occupancy", min_value=0.5, max_value=20.0, value=3.0, step=0.1)
        latitude = st.number_input("Latitude", min_value=32.0, max_value=42.5, value=36.0, step=0.01, format="%.2f")
        longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-119.0, step=0.01, format="%.2f")
    submitted = st.form_submit_button("Predict house value")

if submitted:
    row = pd.DataFrame([{
        "MedInc": medinc, "HouseAge": houseage, "AveRooms": averooms,
        "AveBedrms": avebedrms, "Population": population,
        "AveOccup": aveoccup, "Latitude": latitude, "Longitude": longitude
    }])
    prediction_units = float(model.predict(row)[0])
    prediction_usd = prediction_units * 100000
    st.success(f"Estimated median value: ${prediction_usd:,.0f} USD")
    st.caption("The model predicts in units of $100,000; the app converts the result to USD.")
    st.warning("This is a statistical estimate based on historical California data, not a formal appraisal or current market quote.")
