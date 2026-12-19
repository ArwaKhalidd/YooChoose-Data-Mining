
import streamlit as st

st.set_page_config(
    page_title="Data Analysis & Recommendation System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Data Analysis & Recommendation System")

st.markdown("""
Welcome to our Data Analysis Application!

This application helps you explore, clean, analyze,
and prepare datasets for machine learning.

### Available Features

- **Dataset Explorer:** Upload and understand your dataset.
- **Data Cleaning:** Detect and handle missing, duplicate,
  invalid values, and outliers.
- **Data Visualization:** Explore patterns and relationships.
- **Preprocessing:** Prepare data for machine learning.
- **Recommendation System:** Generate recommendations.
- **Reports:** Export analysis and results.

### Getting Started

Choose a page from the sidebar to start working.
""")

st.sidebar.title("Navigation")
st.sidebar.info(
    "Select a page from the navigation menu."
)
