import streamlit as st
import pickle
import os
import pandas as pd

st.set_page_config(
    page_title="Insurance Charges Prediction",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ Insurance Charges Prediction")

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "stacking_model.pkl"
)

ENCODER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "encoders.pkl"
)

# Load model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(ENCODER_PATH, "rb") as f:
    encoders = pickle.load(f)

# Inputs
age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=25
)

sex = st.selectbox(
    "Sex",
    ["male", "female"]
)

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=60.0,
    value=25.0
)

children = st.number_input(
    "Children",
    min_value=0,
    max_value=10,
    value=0
)

smoker = st.selectbox(
    "Smoker",
    ["yes", "no"]
)

region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)

# Prediction
if st.button("Predict Charges"):

    sex_encoded = encoders["sex"].transform([sex])[0]
    smoker_encoded = encoders["smoker"].transform([smoker])[0]
    region_encoded = encoders["region"].transform([region])[0]

    input_data = pd.DataFrame(
        [[
            age,
            sex_encoded,
            bmi,
            children,
            smoker_encoded,
            region_encoded
        ]],
        columns=[
            "age",
            "sex",
            "bmi",
            "children",
            "smoker",
            "region"
        ]
    )

    prediction = model.predict(input_data)

    st.success(
        f"Estimated Insurance Charges: ₹ {prediction[0]:,.2f}"
    )