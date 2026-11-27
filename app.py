import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("model_features.pkl")

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="",
    layout="centered"
)

st.markdown("""
<style>
.main {background-color: #f8f9fa;}
.block-container {padding-top: 2rem;}
.big-font {font-size:26px !important; font-weight:700;}
.card {
    padding: 1.2rem;
    border-radius: 12px;
    background-color: white;
    box-shadow: 0px 0px 12px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)


st.markdown("<div class='big-font'>📊 Customer Churn Prediction System</div>", unsafe_allow_html=True)
st.write("Real-time machine learning system to identify customers at risk of churn and generate business recommendations.")

st.divider()

# -------------------- INPUT SECTION --------------------

with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🧾 Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1)
        monthly_charges = st.number_input("Monthly Charges", min_value=18.0, max_value=150.0, value=70.0, step=1.0)

        # Auto-calculate total charges
        total_charges = tenure * monthly_charges
        st.info(f"💡 Total Charges (Auto-calculated): {total_charges:.2f}")

        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    with col2:
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No"])

    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# -------------------- ENCODING MAPS ---~-----------------

contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
payment_map = {"Electronic check": 0, "Mailed check": 1, "Bank transfer": 2, "Credit card": 3}
yesno_map = {"Yes": 1, "No": 0}

# -------------------- BUILD FULL FEATURE ROW --------------------

input_dict = dict.fromkeys(features, 0)

input_dict["tenure"] = tenure
input_dict["MonthlyCharges"] = monthly_charges
input_dict["TotalCharges"] = total_charges
input_dict["Contract"] = contract_map[contract]
input_dict["InternetService"] = internet_map[internet]
input_dict["PaymentMethod"] = payment_map[payment]
input_dict["PaperlessBilling"] = yesno_map[paperless]
input_dict["TechSupport"] = yesno_map[tech_support]
input_dict["OnlineSecurity"] = yesno_map[online_security]

input_data = pd.DataFrame([input_dict])

# -------------------- PREDICTION --------------------

if st.button("🔍 Predict Churn Risk"):

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.divider()
    st.subheader("📈 Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk Customer – Likely to Churn")
    else:
        st.success("✅ Low Risk Customer – Likely to Stay")

    st.metric("Churn Probability", f"{probability*100:.2f}%")
    st.progress(int(probability * 100))

    st.subheader("💼 Business Recommendation")

    if probability >= 0.75:
        st.write("""
• Provide special discount offers  
• Assign retention team  
• Priority customer support  
• Personalized service plans
""")

    elif probability >= 0.40:
        st.write("""
• Engagement campaigns  
• Plan upgrade suggestions  
• Feedback collection  
• Improved service benefits
""")

    else:
        st.write("""
• Maintain service quality  
• Loyalty rewards  
• Long-term relationship building
""")

st.divider()
st.caption("End-to-End Data Science System | Customer Retention Analytics")
