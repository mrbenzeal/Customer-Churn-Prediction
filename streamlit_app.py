"""Importing The Python tools For My 'streamlit_app' Script"""
import streamlit as st 
import pandas as pd 
import joblib 
from pathlib import Path 

# Loading Of The Trained Model & The Full Backend Of The streamlit_app
st.set_page_config(page_title="Churn Predictor",page_icon="📉") 
st.title("📉 Customer churn prediction") 
st.caption("Tech4Youth capstone • Obinna Ani (@mrbenzeal) • educational use only") 
@st.cache_resource 

def model(): return joblib.load(Path(__file__).parent/"artifacts/model.joblib") 

with st.form("churn"): 
    tenure=st.number_input("Tenure (months)",0,72,12) 
    contract=st.selectbox("Contract",["Month-to-month","One year","Two year"]) 
    monthly=st.number_input("Monthly charges (USD)",0.0,200.0,65.0,step=1.0) 
    submitted=st.form_submit_button("Predict churn") 

if submitted: 
    sample=pd.DataFrame([{"tenure":tenure,"Contract":contract,"MonthlyCharges":monthly}]) # Create a DataFrame with the user's input values for tenure, contract type, and monthly charges
    chance=float(model().predict_proba(sample)[0,1]);label="Likely to leave" if chance>=.5 else "Likely to stay" # Predict the churn probability using the loaded model and determine the label based on whether the probability is greater than or equal to 0.5
    st.metric("Prediction",label);st.metric("Estimated churn probability",f"{chance:.1%}") # Display the prediction label and the estimated churn probability as metrics in the Streamlit app
    st.info("Risk estimate, not a guarantee. The model uses only the three displayed inputs.") # Display an informational message indicating that the risk estimate is not a guarantee and that the model uses only the three displayed inputs
