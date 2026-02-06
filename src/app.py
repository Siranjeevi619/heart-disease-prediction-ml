import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Set page configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Load Model and Scaler
@st.cache_resource
def load_artifacts():
    try:
        with open('models/model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Load metrics if available
        metrics = None
        if os.path.exists("models/metrics.json"):
            import json
            with open("models/metrics.json", "r") as f:
                metrics = json.load(f)
                
        return model, scaler, metrics
    except FileNotFoundError:
        st.error("Model artifacts not found. Please run the training script first.")
        return None, None, None

model, scaler, metrics = load_artifacts()

def main():
    st.title("❤️ Heart Disease Prediction App")
    
    # Sidebar for Model Info
    st.sidebar.header("Model Info")
    st.sidebar.markdown("Random Forest Classifier")
    if metrics:
        st.sidebar.metric("Model Accuracy", f"{metrics['accuracy']:.2%}")
    
    st.markdown("""
    This application predicts the likelihood of heart disease based on medical attributes.
    Please fill in the details below.
    """)
    
    # Input Form
    with st.form("prediction_form"):
        st.subheader("Patient Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=50)
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
            cp = st.selectbox("Chest Pain Type", options=[1, 2, 3, 4], 
                              format_func=lambda x: {1: "Typical Angina", 2: "Atypical Angina", 3: "Non-anginal Pain", 4: "Asymptomatic"}[x])
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120)
            chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "True" if x == 1 else "False")
            
        with col2:
            restecg = st.selectbox("Resting ECG Results", options=[0, 1, 2], 
                                   format_func=lambda x: {0: "Normal", 1: "ST-T Wave Abnormality", 2: "Left Ventricular Hypertrophy"}[x])
            thalach = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, value=150)
            exang = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
            slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[1, 2, 3],
                                 format_func=lambda x: {1: "Upsloping", 2: "Flat", 3: "Downsloping"}[x])
            ca = st.selectbox("Number of Major Vessels (0-3)", options=[0, 1, 2, 3])
            thal = st.selectbox("Thalassemia", options=[3, 6, 7], 
                                format_func=lambda x: {3: "Normal", 6: "Fixed Defect", 7: "Reversable Defect"}[x])
            
        submit = st.form_submit_button("Predict Probability")
        
    if submit and model is not None:
        # Prepare input vector (must match training feature order)
        # Columns: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
        
        # Display Result
        st.divider()
        st.subheader("Prediction Result")
        
        if prediction == 1:
            st.error(f"**High Risk of Heart Disease** (Probability: {probability:.2%})")
            st.markdown("Please consult a healthcare professional.")
        else:
            st.success(f"**Low Risk of Heart Disease** (Probability: {probability:.2%})")
            st.markdown("Maintain a healthy lifestyle!")

if __name__ == "__main__":
    main()
