
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Celeris Planning Control Tower",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Locate generated dashboard
BASE_DIR = Path(__file__).parent
dashboard_path = BASE_DIR / "dashboard.html"

# Display dashboard
if dashboard_path.exists():
    html_content = dashboard_path.read_text(encoding="utf-8")

    components.html(
        html_content,
        height=1200,
        scrolling=True
    )
else:
    st.error("Dashboard HTML not found!")
    st.info("Please run build_dashboard.py first.")
