import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. Load the saved model and scaler
model = pickle.load(open('heart_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# 2. Website UI
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")
st.title("❤️ Heart Disease Diagnostic Tool")
st.write("Enter the patient details below to predict the risk of heart disease.")

# 3. Input Fields (Matching your 13 dataset columns)
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Male" if x==1 else "Female")
    cp = st.selectbox("Chest Pain Type (0-3)", options=[0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", value=120)
    chol = st.number_input("Serum Cholestoral (mg/dl)", value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1])

with col2:
    restecg = st.selectbox("Resting ECG Results (0-2)", options=[0, 1, 2])
    thalach = st.number_input("Max Heart Rate Achieved", value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[0, 1])
    oldpeak = st.number_input("ST Depression (Oldpeak)", value=1.0)
    slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (0-3)", options=[0, 1, 2, 3])
    thal = st.selectbox("Thal (1 = Normal; 2 = Fixed; 3 = Reversible)", options=[1, 2, 3])

# 4. Prediction Logic
if st.button("Predict Result"):
    # Arrange inputs into the exact order the model expects
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    
    # Scale the input
    input_scaled = scaler.transform(input_data)
    
    # Predict
    prediction = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠️ HIGH RISK: The model predicts heart disease (Confidence: {prob:.2%})")
    else:
        st.success(f"✅ LOW RISK: No heart disease detected (Confidence: {1-prob:.2%})")