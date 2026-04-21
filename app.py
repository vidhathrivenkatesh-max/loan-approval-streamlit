import streamlit as st
import pandas as pd
import joblib

# ----------------------------
# Page settings
# ----------------------------
st.set_page_config(
    page_title="Loan Approval Evaluation App",
    page_icon="🏦",
    layout="centered"
)

# ----------------------------
# Load trained model
# ----------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# ----------------------------
# Title
# ----------------------------
st.title("🏦 Loan Approval Evaluation App")
st.subheader("Are Banks Rejecting the Right Applicants?")
st.write(
    "This app evaluates historical loan approval decisions using applicant details and a trained machine learning model."
)

st.warning(
    "This model predicts historical approval consistency, not actual repayment or default risk."
)

# ----------------------------
# User input
# ----------------------------
st.header("Enter Applicant Details")

age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Income", min_value=0.0, value=50000.0, step=1000.0)
loan_amount = st.number_input("Loan Amount", min_value=0.0, value=20000.0, step=1000.0)
credit_score = st.number_input("Credit Score", min_value=300.0, max_value=900.0, value=700.0)
years_experience = st.number_input("Years of Experience", min_value=0, max_value=50, value=5)

gender = st.selectbox("Gender", ["Male", "Female"])
education = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD", "Unknown"])
city = st.selectbox("City", ["New York", "Chicago", "Houston", "San Francisco"])
employment_type = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Unemployed"])

# ----------------------------
# Prepare input data
# ----------------------------
input_df = pd.DataFrame([{
    "Age": age,
    "Income": income,
    "LoanAmount": loan_amount,
    "CreditScore": credit_score,
    "YearsExperience": years_experience,
    "Gender": gender,
    "Education": education,
    "City": city,
    "EmploymentType": employment_type
}])

st.subheader("Applicant Profile")
st.dataframe(input_df, use_container_width=True)

# ----------------------------
# Prediction
# ----------------------------
if st.button("Predict Loan Approval"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Predicted Decision: Approved")
    else:
        st.error("Predicted Decision: Rejected")

    st.metric("Approval Probability", f"{probability:.2%}")

    if probability >= 0.75:
        st.info("Interpretation: High approval likelihood")
    elif probability >= 0.50:
        st.info("Interpretation: Moderate approval likelihood")
    else:
        st.info("Interpretation: Low approval likelihood")

# ----------------------------
# Project summary
# ----------------------------
st.markdown("---")
st.subheader("Model Summary")
st.write("**Final Model:** Random Forest")
st.write("**Accuracy:** 96.2%")
st.write("**ROC-AUC:** 0.941")
st.write(
    "This model was developed to evaluate consistency in historical loan approval decisions."
)

st.subheader("Important Limitation")
st.write(
    "The target variable used here is historical loan approval, not actual repayment or default outcome. "
    "So this app should be treated as a decision-support prototype, not as proof that past bank decisions were right or wrong."
)
