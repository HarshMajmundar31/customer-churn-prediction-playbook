
import sys
from pathlib import Path

import streamlit as st

# Add the project root to the Python import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard.dataset_workspace import clear_dataset_state, render_dataset_workspace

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

    selected_page = st.radio(
        "Navigation",
        ["Home", "Dataset Workspace"]
    )

    st.divider()

    st.info("Development Preview")
    st.caption("Authentication coming soon.")


# Page navigation
if selected_page == "Dataset Workspace":

    render_dataset_workspace()

    st.stop()

clear_dataset_state()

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
    st.button("Login", disabled=True, width="stretch")

with col2:
    st.button("Create Account", disabled=True, width="stretch")

st.caption("Open Dataset Workspace to try the synthetic demo. Account access is coming soon.")

st.divider()

# Footer
st.caption("ChurnIQ | Customer Churn Prediction & Retention Platform")
