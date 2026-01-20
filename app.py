# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# --- 1. Load Model and Preprocessor ---
@st.cache_resource
def load_assets():
    """Load the trained Keras model and the preprocessor."""
    try:
        model = load_model("salary_predictor.keras")
        preprocessor = joblib.load("salary_preprocessor.joblib")
        return model, preprocessor
    except Exception as e:
        st.error(
            "Error loading files. Make sure 'salary_predictor.keras' "
            "and 'salary_preprocessor.joblib' are in the same folder. "
            f"Error: {e}"
        )
        st.stop()

model, preprocessor = load_assets()

# --- 2. Streamlit UI and Input Collection ---
st.title("📱 Smartphone Sales / Quantity Predictor")
st.markdown("Enter smartphone specifications to predict the target value.")

# Columns must match the CSV exactly and in the same order
COLUMNS = [
    'Brand',
    'RAM_GB',
    'Storage_GB',
    'Screen_Size',
    'Price_USD',
    'Battery_mAh',
    'OS',
    'Rating',
    'Quantity_Sold'
]

st.header("1. Core Specifications")
col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox(
        "Brand:",
        ["Apple", "Samsung", "Xiaomi", "Google", "OnePlus", "Huawei", "Other"]
    )
    os = st.selectbox(
        "Operating System (OS):",
        ["Android", "iOS", "Other"]
    )

with col2:
    ram = st.slider("RAM (GB):", min_value=1, max_value=32, value=8)
    storage = st.selectbox("Storage (GB):", [32, 64, 128, 256, 512, 1024], index=2)

st.header("2. Market & Specs")
col3, col4, col5 = st.columns(3)

with col3:
    price = st.number_input(
        "Unit Price (Price_USD):",
        min_value=50.0, max_value=3000.0, value=500.0, step=10.0
    )
    rating = st.slider(
        "Customer Rating (1.0 - 5.0):",
        min_value=1.0, max_value=5.0, value=4.5, step=0.1
    )

with col4:
    screen = st.number_input(
        "Screen Size (Inches):",
        min_value=4.0, max_value=8.0, value=6.5, step=0.1
    )

with col5:
    battery = st.number_input(
        "Battery (mAh):",
        min_value=2000, max_value=8000, value=4500, step=100
    )
    quantity = st.number_input(
        "Quantity_Sold (expected / current):",
        min_value=1, max_value=100000, value=1000, step=10
    )

# --- 3. Prediction Logic ---
if st.button("Predict", type="primary"):
    # Order must match COLUMNS exactly
    input_df = pd.DataFrame(
        [[brand, ram, storage, screen, price, battery, os, rating, quantity]],
        columns=COLUMNS
    )

    try:
        # Preprocess
        scaled_data = preprocessor.transform(input_df)

        # Predict (model trained on log1p(target))
        log_pred = model.predict(scaled_data)

        # Inverse of log1p
        pred_value = np.expm1(log_pred)[0][0]

        st.success("✅ Prediction:")
        st.header(f"{pred_value:,.2f}")

        st.caption("This value is in the same unit as the training target (e.g., Quantity_Sold or Revenue).")

    except ValueError as e:
        st.error(f"Input error. Check that values match training data. Details: {e}")

with st.sidebar:
    st.info("This app uses only the original columns from D:\\smartphone_sales_dataset.csv.")

model.save("salary_predictor.keras")
joblib.dump(preprocessor, "salary_preprocessor.joblib")