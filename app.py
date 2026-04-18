# ================================
# PROFESSIONAL STREAMLIT DASHBOARD
# ================================
import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Employee Attrition AI",
    page_icon="📊",
    layout="wide"
)

# -------------------------------
# LOAD MODEL
# -------------------------------
model = joblib.load("models/attrition_model.pkl")

# -------------------------------
# CUSTOM CSS (UI DESIGN)
# -------------------------------
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
h1, h2, h3 {
    color: white;
}
.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}
.metric-card {
    background-color: #1c1f26;
    padding: 20px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------
st.title("🚀 Employee Attrition Prediction System")
st.markdown("### AI-powered HR Analytics Dashboard")

st.markdown("---")

# -------------------------------
# LAYOUT (2 COLUMNS)
# -------------------------------
col1, col2 = st.columns([1, 2])

# -------------------------------
# INPUT PANEL (LEFT SIDE)
# -------------------------------
with col1:
    st.subheader("📥 Employee Input")

    age = st.slider("Age", 18, 60, 30)
    income = st.slider("Monthly Income", 1000, 20000, 5000)
    distance = st.slider("Distance From Home", 1, 30, 10)
    job_level = st.slider("Job Level", 1, 5, 2)
    years = st.slider("Years At Company", 0, 40, 5)
    satisfaction = st.slider("Job Satisfaction", 1, 4, 3)

    predict_btn = st.button("🔍 Predict Attrition")

# -------------------------------
# OUTPUT PANEL (RIGHT SIDE)
# -------------------------------
with col2:
    st.subheader("📊 Prediction Results")

    if predict_btn:
        input_data = pd.DataFrame({
            'Age': [age],
            'MonthlyIncome': [income],
            'DistanceFromHome': [distance],
            'JobLevel': [job_level],
            'YearsAtCompany': [years],
            'JobSatisfaction': [satisfaction]
        })

        # Match model features
        model_features = model.feature_names_in_
        for col in model_features:
            if col not in input_data.columns:
                input_data[col] = 0

        input_data = input_data[model_features]

        prediction = model.predict(input_data)[0]

        # -------------------------------
        # RESULT DISPLAY
        # -------------------------------
        if prediction == 1:
            st.error("⚠️ High Risk: Employee Likely to Leave")
        else:
            st.success("✅ Low Risk: Employee Likely to Stay")

        # -------------------------------
        # METRICS CARDS
        # -------------------------------
        st.markdown("### 📈 Key Factors")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Satisfaction", satisfaction)
        with c2:
            st.metric("Income", income)
        with c3:
            st.metric("Experience", years)

        # -------------------------------
        # INSIGHTS
        # -------------------------------
        st.markdown("### 🔍 AI Insights")

        if satisfaction <= 2:
            st.warning("Low job satisfaction increases attrition risk")

        if income < 3000:
            st.warning("Low salary may lead to attrition")

        if years < 2:
            st.warning("New employees are more likely to leave")

        if distance > 20:
            st.warning("Long commute increases attrition risk")

    else:
        st.info("Enter employee details and click **Predict Attrition**")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown("Built with ❤️ using Machine Learning & Streamlit")