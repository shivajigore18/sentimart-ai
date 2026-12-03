"""Main Streamlit application entry point."""

from __future__ import annotations

import streamlit as st

from database.db import init_db
from pages import (
    about,
    analyze,
    comparison,
    confirm_product,
    dashboard,
    home,
    review_explorer,
)
from utils.ui_helpers import inject_custom_css

st.set_page_config(
    page_title="Sentimart AI — E-Commerce Review Sentiment Analysis",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
st.session_state["theme_mode"] = "Dark"

with st.sidebar:
    st.markdown("### 🛍️ Sentimart AI")
    st.caption("Multilingual Review Intelligence")
    st.markdown(
        '<span class="source-pill">Black & Red SaaS Edition</span>',
        unsafe_allow_html=True,
    )
    st.divider()

inject_custom_css()

pages_map = {
    "home": st.Page(home.render, title="Home", icon="🏠", url_path="home", default=True),
    "analyze": st.Page(analyze.render, title="Analyze Product", icon="🔍", url_path="analyze"),
    "confirm": st.Page(confirm_product.render, title="Confirm Product", icon="✅", url_path="confirm"),
    "dashboard": st.Page(dashboard.render, title="Sentiment Dashboard", icon="📊", url_path="dashboard"),
    "comparison": st.Page(comparison.render, title="Product Comparison", icon="⚖️", url_path="comparison"),
    "explorer": st.Page(review_explorer.render, title="Review Explorer", icon="📝", url_path="explorer"),
    "about": st.Page(about.render, title="About Project", icon="ℹ️", url_path="about"),
}
st.session_state["_nav_pages"] = pages_map

navigation = st.navigation(list(pages_map.values()))

with st.sidebar:
    st.caption("Supported Platforms")
    st.markdown("- Amazon India\n- Flipkart\n- Meesho\n- CSV & Manual Input")

navigation.run()
