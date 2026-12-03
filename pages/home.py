"""Home page featuring project overview, URL identification, and demo datasets."""

from __future__ import annotations

import html

import streamlit as st

from database.db import init_db, list_analysis_history
from services.base_adapter import RetrievalStatus
from services.providers.registry import identify_product_metadata
from services.review_processor import list_sample_products, load_sample_reviews
from utils.import_ui import run_and_open_dashboard, sync_prefill_from_result
from utils.ui_helpers import navigate_to


def render() -> None:
    """Render the SaaS Home landing page."""
    init_db()

    st.markdown(
        """
        <div class="saas-hero">
            <h1>Sentimart AI — E-Commerce Review Sentiment Intelligence</h1>
            <p>
                Analyze customer opinions across <b>Amazon India</b>, <b>Flipkart</b>, and <b>Meesho</b>
                using multilingual Transformer NLP. Identify and confirm the exact product before running
                sentiment classification, compare products, and export detailed reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Analyze a Product URL")
    st.caption(
        "Paste a product link from Amazon India, Flipkart, or Meesho. "
        "We identify product details first so you can confirm the product before any analysis begins."
    )

    with st.form("home_url_form", clear_on_submit=False):
        col_input, col_btn = st.columns([4, 1])
        with col_input:
            url_input = st.text_input(
                "Product URL",
                placeholder="https://www.amazon.in/dp/B09XS7JWHH  or  https://dl.flipkart.com/s/...",
                label_visibility="collapsed",
                value=st.session_state.get("pending_url", ""),
            )
        with col_btn:
            submitted = st.form_submit_button("Analyze Product", type="primary", use_container_width=True)

    if submitted:
        st.session_state["pending_url"] = url_input.strip()
        with st.spinner("Detecting marketplace and identifying product metadata..."):
            meta = identify_product_metadata(url_input)

        if meta.status in {RetrievalStatus.INVALID_URL, RetrievalStatus.UNSUPPORTED_PLATFORM}:
            st.error(meta.message)
        else:
            st.session_state["pending_product_metadata"] = meta
            st.session_state.pop("confirmed_fallback_result", None)
            sync_prefill_from_result(meta)
            navigate_to("confirm")

    st.divider()
    st.subheader("Demo / Sample Product Datasets (Testing Only)")
    st.caption(
        "Clearly labeled demonstration datasets from `data/sample_reviews.csv` for testing charts and NLP models — never presented as live product reviews."
    )

    sample_products = list_sample_products()
    if sample_products:
        cols = st.columns(min(3, len(sample_products)))
        for idx, item in enumerate(sample_products):
            with cols[idx % len(cols)]:
                st.markdown(
                    f"""
                    <div class="section-card">
                        <div style="font-size:0.8rem; color:#FF6B73; font-weight:600;">DEMO SAMPLE · {html.escape(item['platform_name'])}</div>
                        <div style="font-size:1.05rem; font-weight:700; margin:0.2rem 0; color:#FFFFFF;">{html.escape(item['product_name'])}</div>
                        <div style="font-size:0.85rem; color:#B3B3B3;">{html.escape(item['review_count'])} sample reviews (English + Hinglish)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Analyze Demo Sample",
                    key=f"home_sample_{idx}",
                    use_container_width=True,
                ):
                    raw = load_sample_reviews(item["product_name"])
                    run_and_open_dashboard(
                        raw_reviews=raw,
                        product_name=item["product_name"],
                        platform_name=item["platform_name"],
                        source_type="sample_dataset",
                        source_detail="Demo Sample Dataset (Testing Only — Not Live Reviews)",
                    )

    st.divider()
    st.subheader("Recent Analysis History")
    history = list_analysis_history(limit=8)
    if not history:
        st.info("No analyses saved yet. Paste a product URL, upload a CSV, or run a demo sample dataset above.")
    else:
        for row in history:
            c1, c2, c3, c4, c5 = st.columns([3, 1.5, 1.2, 1.3, 1])
            c1.markdown(f"**{row['product_name']}**  \n`{row['platform_name']}` · {row['source_detail']}")
            c2.metric("Reviews", row["total_reviews"])
            c3.metric("Score", f"{row['overall_sentiment_score']:.1f}/100")
            c4.metric("Positive", f"{row['positive_pct']:.1f}%")
            if c5.button("View", key=f"hist_open_{row['analysis_id']}", use_container_width=True):
                st.session_state["active_analysis_id"] = row["analysis_id"]
                navigate_to("dashboard")
