import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Load the model
model = joblib.load('XGBoost.pkl')

# Define feature options
Educational_options = {    
    0: 'Secondary Education (0)',    
    1: 'Higher Education (1)',    
    2: 'Labor Force (2)'
}

# Define feature names
feature_names = [    
    "Age", "Gender", "Educational", "Height", "Weight",    
    "Waist_circumference", "Hip_circumference", "Hypertension", "DM"
]

# Streamlit user interface
st.title("Liver Fibrosis Risk Prediction Calculator")

# age: numerical input
Age = st.number_input("Age:", min_value=15, max_value=85, value=50) 

# Gender: categorical selection
Gender = st.selectbox("Gender (0=Female, 1=Male):", options=[0, 1], format_func=lambda x: 'Female (0)' if x == 0 else 'Male (1)')

# Educational: categorical selection
Educational = st.selectbox("Educational:", options=list(Educational_options.keys()), format_func=lambda x: Educational_options[x])

# Height: numerical input
Height = st.number_input("Height:", min_value=140, max_value=193, value=170) 

# Weight: numerical input
Weight = st.number_input("Weight:", min_value=36, max_value=130, value=70)

# Waist_circumference: numerical input
Waist_circumference = st.number_input("Waist_circumference:", min_value=45, max_value=132, value=70)

# Hip_circumference: numerical input
Hip_circumference = st.number_input("Hip_circumference:", min_value=45, max_value=140, value=70)

# Hypertension: categorical selection
Hypertension = st.selectbox("Hypertension (0=No, 1=Yes):", options=[0, 1], format_func=lambda x: 'No (0)' if x == 0 else 'Yes (1)')

# DM: categorical selection
DM = st.selectbox("DM (0=No, 1=Yes):", options=[0, 1], format_func=lambda x: 'No (0)' if x == 0 else 'Yes (1)')

# Process inputs and make predictions
feature_values = ["Age", "Gender", "Educational", "Height", "Weight","Waist_circumference", "Hip_circumference", "Hypertension", "DM"]
features = np.array([feature_values])

if st.button("Predict"):    
    # Predict class and probabilities    
    predicted_class = model.predict(features)[0]    
    predicted_proba = model.predict_proba(features)[0]
    
    # Display prediction results    
    st.write(f"**Predicted Class:** {predicted_class}")    
    st.write(f"**Prediction Probabilities:** {predicted_proba}")
    
    # Generate advice based on prediction results    
    probability = predicted_proba[predicted_class] * 100
    
    if predicted_class == 1:        
         advice = (            
           f"Our model indicates that you have a high risk of liver fibrosis. "
           f"The predicted probability of developing significant liver fibrosis is {probability:.1f}%. "
           "While this is an estimate, it suggests that you may be at considerable risk. "
           "I recommend consulting a hepatologist or a liver specialist as soon as possible for further evaluation, "
           "to confirm the diagnosis and discuss appropriate management or treatment options."       
           )
    else:        
         advice = (            
           f"Our model indicates that you have a low risk of liver fibrosis. "
           f"The predicted probability of not having significant liver fibrosis is {probability:.1f}%. "
           "However, it is still important to maintain a healthy lifestyle to support liver health. "
           "Regular monitoring and periodic check-ups are recommended, especially if you have risk factors such as obesity, diabetes, or a history of liver disease."
           )
    st.write(advice)

    # Calculate SHAP values and display force plot    
    explainer = shap.TreeExplainer(model)    
    shap_values = explainer.shap_values(pd.DataFrame([feature_values], columns=feature_names))

    shap.force_plot(explainer.expected_value, shap_values[0], pd.DataFrame([feature_values], columns=feature_names), matplotlib=True)    
    plt.savefig("shap_force_plot.png", bbox_inches='tight', dpi=1200) 

    st.image("shap_force_plot.png")