import streamlit as st
import pickle
import numpy as np

st.title("🏥 Disease Prediction System")

try:
    model = pickle.load(open("model.pkl", "rb"))

    st.write("Select your symptoms:")

    fever = st.selectbox("Fever", [0,1])
    cough = st.selectbox("Cough", [0,1])
    headache = st.selectbox("Headache", [0,1])
    fatigue = st.selectbox("Fatigue", [0,1])
    body_pain = st.selectbox("Body Pain", [0,1])

    if st.button("Predict Disease"):
        input_data = np.array([[fever, cough, headache, fatigue, body_pain]])
        prediction = model.predict(input_data)
        st.success(f"Predicted Disease: {prediction[0]}")

except Exception as e:
    st.error(f"Error: {e}")