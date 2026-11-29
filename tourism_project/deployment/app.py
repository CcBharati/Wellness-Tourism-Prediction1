import streamlit as st
import pandas as pd
import joblib
import os

# Set page configuration
st.set_page_config(
    page_title="Wellness Tourism Package Predictor",
    page_icon="🌴",
    layout="wide"
)

st.title("🌴 Visit with Us — Wellness Tourism Package Predictor")
st.markdown("Predict whether a customer is likely to purchase the new Wellness Tourism Package.")

# Load the trained model
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    if not os.path.exists(model_path):
        # Fallback to local root if path varies
        model_path = "tourism_project/deployment/model.joblib"
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Failed to load the trained model: {e}")
    st.stop()

# User Inputs Sidebar / Columns
st.sidebar.header("📋 Customer Information Input")

def get_user_inputs():
    age = st.sidebar.number_input("Age", min_value=18, max_value=90, value=35)
    typeof_contact = st.sidebar.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
    city_tier = st.sidebar.selectbox("City Tier", [1, 2, 3])
    occupation = st.sidebar.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    num_person = st.sidebar.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=2)
    preferred_star = st.sidebar.selectbox("Preferred Property Star Rating", [3.0, 4.0, 5.0])
    marital_status = st.sidebar.selectbox("Marital Status", ["Single", "Married", "Unmarried", "Divorced"])
    num_trips = st.sidebar.number_input("Average Annual Trips", min_value=0, max_value=30, value=3)
    passport = st.sidebar.selectbox("Passport Holder", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    own_car = st.sidebar.selectbox("Owns a Car", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    num_children = st.sidebar.number_input("Children Below 5", min_value=0, max_value=5, value=0)
    designation = st.sidebar.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.sidebar.number_input("Monthly Income", min_value=1000, max_value=100000, value=25000)

    st.sidebar.header("📞 Sales Interaction Details")
    pitch_satisfaction = st.sidebar.slider("Pitch Satisfaction Score", 1, 5, 3)
    product_pitched = st.sidebar.selectbox("Product Pitched", ["Deluxe", "Basic", "Standard", "Super Deluxe", "King"])
    num_followups = st.sidebar.number_input("Number of Follow-ups", min_value=0, max_value=10, value=3)
    duration_pitch = st.sidebar.number_input("Duration of Pitch (mins)", min_value=1, max_value=120, value=15)

    input_data = {
        'Age': [age],
        'TypeofContact': [typeof_contact],
        'CityTier': [city_tier],
        'Occupation': [occupation],
        'Gender': [gender],
        'NumberOfPersonVisiting': [num_person],
        'PreferredPropertyStar': [preferred_star],
        'MaritalStatus': [marital_status],
        'NumberOfTrips': [num_trips],
        'Passport': [passport],
        'OwnCar': [own_car],
        'NumberOfChildrenVisiting': [num_children],
        'Designation': [designation],
        'MonthlyIncome': [monthly_income],
        'PitchSatisfactionScore': [pitch_satisfaction],
        'ProductPitched': [product_pitched],
        'NumberOfFollowups': [num_followups],
        'DurationOfPitch': [duration_pitch]
    }
    return pd.DataFrame(input_data)

user_df = get_user_inputs()

# Display input summary
with st.expander("🔍 View Input Summary Dataframe", expanded=False):
    st.dataframe(user_df)

st.divider()

# Make Prediction
if st.button("🚀 Predict Purchase Likelihood", type="primary"):
    try:
        prediction = model.predict(user_df)[0]
        probability = model.predict_proba(user_df)[0][1]

        st.subheader("🎯 Prediction Result")

        if prediction == 1:
            st.success(f"**High Potential Customer!** The customer is **likely to purchase** the Wellness Package. (Confidence: {probability:.1%})")
            st.balloons()
        else:
            st.warning(f"**Low Potential Customer.** The customer is **unlikely to purchase** the package. (Confidence: {(1 - probability):.1%})")

        st.progress(float(probability), text=f"Purchase Probability: {probability:.1%}")

    except Exception as e:
        st.error(f"Error executing prediction: {e}")
