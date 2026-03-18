import streamlit as st
import pandas as pd
import joblib

# 1. Load the exported pipeline
# This contains the Scaler, Encoder, and the Best Model
model = joblib.load('telco_churn_pipeline.pkl')

st.title("Telco Customer Churn Predictor")
st.markdown("Enter customer details below to predict the likelihood of churn.")

# 2. Create Input Fields for the UI
# We need to match the exact column names from the original dataset
col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=600.0)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

with col2:
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])

# 3. Create a Dictionary for the input data
input_data = {
    'gender': 'Male', # Adding default values for fields we didn't put in UI
    'SeniorCitizen': 0,
    'Partner': 'No',
    'Dependents': 'No',
    'tenure': tenure,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': internet_service,
    'OnlineSecurity': 'No',
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': tech_support,
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': contract,
    'PaperlessBilling': paperless,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges
}

# 4. Predict button
if st.button("Predict Churn"):
    # Convert input dict to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # The pipeline handles scaling and encoding automatically!
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    if prediction == 1:
        st.error(f"High Risk: This customer is likely to CHURN. (Probability: {probability:.2%})")
    else:
        st.success(f"Low Risk: This customer is likely to STAY. (Probability of Churn: {probability:.2%})")
