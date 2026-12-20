import streamlit as st
import pandas as pd
import joblib

model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

st.title("Heart stroke prediction using KNN")
st.markdown("Provide the following details")

age = st.slider("Age", 18, 100, 50)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain_type = st.selectbox("Chest Pain Type", ["TA", "ATA", "NAP", "ASY"])
resting_blood_pressure = st.number_input("Resting Blood Pressure", 80, 200, 120)
cholesterol = st.number_input("Cholesterol", 100, 600, 200)
fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
rest_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
exercise_induced_angina = st.selectbox("Exercise Induced Angina", ["Y", "N"])
oldpeak = st.number_input("Oldpeak (ST depression induced by exercise)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Downsloping"])

if st.button("Predict"):
    input_data = pd.DataFrame({
        'Age': [age],
        'RestingBP': [resting_blood_pressure],
        'Cholesterol': [cholesterol],
        'FastingBS': [1 if fasting_blood_sugar == "Yes" else 0],
        'MaxHR': [max_hr],
        'Oldpeak': [oldpeak],
        'Sex_' + sex: [1],
        'ChestPainType_' + chest_pain_type: [1],
        'RestingECG_' + rest_ecg: [1],
        'ExerciseAngina_' + exercise_induced_angina: [1],
        'ST_Slope_' + st_slope: [1]
    })


    input_data = input_data.reindex(
        columns=scaler.feature_names_in_,
        fill_value=0
    )


    input_data_scaled = scaler.transform(input_data)


    prediction = model.predict(input_data_scaled)

    if prediction[0] == 1:
        st.error("The model predicts that you are at risk of heart stroke.")
    else:
        st.success("The model predicts that you are not at risk of heart stroke.")
