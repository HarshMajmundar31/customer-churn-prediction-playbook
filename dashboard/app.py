
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar
with st.sidebar:
    st.title("📊 ChurnIQ")
    st.caption("Customer Intelligence Platform")
    st.divider()
    st.info("Public Preview")
    st.caption("Authentication coming soon.")

# Hero section
st.title("ChurnIQ")
st.subheader("Predict Churn. Retain Customers. Drive Growth.")

st.write(
    """
    An intelligent customer churn prediction and retention
    platform powered by machine learning and data analytics.
    """
)

st.divider()

# Platform features
st.header("Platform Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 📊 Customer Analytics")
    st.write(
        "Understand customer behaviour and identify churn trends."
    )

with col2:
    st.markdown("### 🤖 Churn Prediction")
    st.write(
        "Identify customers at risk using machine learning."
    )

with col3:
    st.markdown("### 🎯 Retention Strategy")
    st.write(
        "Develop targeted customer retention recommendations."
    )

st.divider()

# Technology stack
st.header("Powered By")

st.write(
    "Python · SQL · XGBoost · SHAP · Streamlit · Plotly"
)

# Account access
st.header("Get Started")

st.write(
    "Create an account to access advanced analytics, "
    "customer predictions and retention tools."
)

col1, col2 = st.columns(2)

with col1:
    st.button("Login", disabled=True, use_container_width=True)

with col2:
    st.button("Create Account", disabled=True, use_container_width=True)

st.caption("Account registration and login are coming soon.")

st.divider()

# Footer
st.caption("ChurnIQ | Customer Churn Prediction & Retention Platform")
