import streamlit as st
import numpy as np
import pickle

# ----------------------------------
# Page config
# ----------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price")
st.write("Enter the features in the house:")

# ----------------------------------
# Load model and scaler
# ----------------------------------
@st.cache_resource
def load_artifacts():
    with open("new_Lr_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler

model, scaler = load_artifacts()

# ----------------------------------
# Feature inputs
# ----------------------------------
feature_inputs = {
    'Area': st.number_input('Area', min_value=0, value=10),
    'Bedrooms': st.number_input('Bedrooms', min_value=0, value=10),
    'Bathrooms': st.number_input('Bathrooms', min_value=0, value=10),
    'Floors': st.number_input('Floors', min_value=0, value=10),
    'YearBuilt': st.number_input('YearBuilt', min_value=0, value=50),
    'Location_Rural': st.number_input('Location_Rural', min_value=0, value=11),
    'Location_Urban': st.number_input('Location_Urban', min_value=0, value=34),
    'Location_Suburban': st.number_input('Location_Suburban', min_value=0, value=25),
    'Condition_Poor': st.number_input('Condition_Poor', min_value=0, value=3),
    'Condition_Fair': st.number_input('Condition_Fair', min_value=0, value=5),
    'Condition_Good': st.number_input('Condition_Good', min_value=0, value=9),
    'Garage_No': st.number_input('Garage_No', min_value=0, value=10),
    'Garage_Yes': st.number_input('Garage_Yes', min_value=0, value=10),
}

# Maintain correct feature order
feature_names = list(feature_inputs.keys())
input_values = [feature_inputs[f] for f in feature_names]

# ----------------------------------
# Prediction
# ----------------------------------
if st.button("Predict Price of the house"):
    input_array = np.array(input_values).reshape(1, -1)

    # Scale input
    scaled_input = scaler.transform(input_array)

    # Predict
    prediction = model.predict(scaled_input)

    st.success(f"🏠 Predicted Price of the House: **{int(prediction[0])}**")