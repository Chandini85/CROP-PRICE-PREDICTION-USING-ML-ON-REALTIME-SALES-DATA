import streamlit as st
import pickle
import datetime

# ---------------------------------------------------------
# Load model + encoders
# ---------------------------------------------------------
with open("crop_model.pkl", "rb") as f:
    model, le_state, le_crop = pickle.load(f)

# ---------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------
st.title("Crop Price Prediction")

# -----------------------
# Input fields
# -----------------------

state = st.selectbox("Select State", le_state.classes_)

crop = st.selectbox("Select Crop", le_crop.classes_)

date = st.date_input("Select Date", datetime.date.today())

day = date.day
month = date.month
year = date.year

# -----------------------
# Predict Button
# -----------------------
if st.button("Predict Price Category"):
    # Convert to encoded values
    state_enc = le_state.transform([state])[0]
    crop_enc = le_crop.transform([crop])[0]

    input_data = [[state_enc, crop_enc, day, month, year]]

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Price Category: **{prediction.upper()}**")

