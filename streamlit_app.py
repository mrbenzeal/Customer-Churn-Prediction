"""Importing The Python tools For My 'streamlit_app' Script"""
import streamlit as st # Streamlit is an open-source Python library that allows you to create interactive web applications for data science and machine learning projects with minimal effort. It provides a simple way to build user interfaces and visualize data.
import pandas as pd # Pandas is a popular Python library for data manipulation and analysis. It provides data structures like DataFrames that make it easy to work with structured data.
import joblib # Joblib is a library for efficiently serializing and deserializing Python objects, often used for saving and loading machine learning models.
from pathlib import Path # The pathlib module provides an object-oriented interface for working with file system paths. It allows you to manipulate and interact with file paths in a more intuitive way compared to traditional string-based methods.

"""Loading Of The Trained Model & The Full Backend Of The 'streamlit_app' """
st.set_page_config(page_title="Churn Predictor",page_icon="📉") # Set the page configuration for the Streamlit app
st.title("📉 Customer churn prediction") # Set the title of the Streamlit app
st.caption("Tech4Youth capstone • Obinna Ani (@mrbenzeal) • educational use only") # Set a caption for the Streamlit app
@st.cache_resource # Cache the model loading function to improve performance by avoiding reloading the model on every interaction

def model(): return joblib.load(Path(__file__).parent/"artifacts/model.joblib") # Load the machine learning model from a joblib file located in the "artifacts" directory relative to the current script's location

with st.form("churn"): # Create a form in the Streamlit app for user input
    tenure=st.number_input("Tenure (months)",0,72,12) # Create a number input field for the user's tenure in months, with a range from 0 to 72 and a default value of 12
    contract=st.selectbox("Contract",["Month-to-month","One year","Two year"]) # Create a select box for the user to choose their contract type from three options
    monthly=st.number_input("Monthly charges (USD)",0.0,200.0,65.0,step=1.0) # Create a number input field for the user's monthly charges in USD, with a range from 0.0 to 200.0, a default value of 65.0, and a step size of 1.0
    submitted=st.form_submit_button("Predict churn") # Create a submit button for the form that triggers the churn prediction when clicked

if submitted: # If the form is submitted, execute the following code block
    sample=pd.DataFrame([{"tenure":tenure,"Contract":contract,"MonthlyCharges":monthly}]) # Create a DataFrame with the user's input values for tenure, contract type, and monthly charges
    chance=float(model().predict_proba(sample)[0,1]);label="Likely to leave" if chance>=.5 else "Likely to stay" # Predict the churn probability using the loaded model and determine the label based on whether the probability is greater than or equal to 0.5
    st.metric("Prediction",label);st.metric("Estimated churn probability",f"{chance:.1%}") # Display the prediction label and the estimated churn probability as metrics in the Streamlit app
    st.info("Risk estimate, not a guarantee. The model uses only the three displayed inputs.") # Display an informational message indicating that the risk estimate is not a guarantee and that the model uses only the three displayed inputs
