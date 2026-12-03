"""Home page featuring project overview, prominent URL input, and quick demos."""

from __future__ import annotations

import html

import streamlit as st

from database.db import init_db, list_analysis_history
from services.base_adapter import RetrievalStatus
from services.review_processor import (
    analyze_product_url,
    list_sample_products,
    load_sample_reviews,
)
from services.analysis import run_sentiment_pipeline
from utils.ui_helpers import get_cached_analyzer, navigate_to


def render() -> None:
    """Render the SaaS Home landing page."""
    init_db()

    st.markdown(
        """
        <div class="saas-hero">
            <h1>Sentimart AI — E-Commerce Review Sentiment Intelligence</h1>
            <p>
                Analyze customer opinions across <b>Amazon India</b>, <b>Flipkart</b>, and <b>Meesho</b>
                using multilingual Transformer NLP. Detect true positive, negative, and neutral sentiment,
                separate star ratings from text polarity, compare competing products, and export reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Analyze a Product URL")
    st.caption(
        "Paste a product link from Amazon India, Flipkart, or Meesho. "
        "Only permitted public metadata or configured authorized feeds are queried — anti-bot walls and CAPTCHAs are never bypassed."
    )

    with st.form("home_url_form", clear_on_submit=False):
        col_input, col_btn = st.columns([4, 1])
        with col_input:
            url_input = st.text_input(
                "Product URL",
                placeholder="https://www.amazon.in/dp/B09XS7JWHH  or  https://www.flipkart.com/...",
                label_visibility="collapsed",
                value=st.session_state.get("pending_url", ""),
            )
        with col_btn:
            submitted = st.form_submit_button("Analyze Product", type="primary", use_container_width=True)

    if submitted:
        st.session_state["pending_url"] = url_input.strip()
        with st.spinner("Validating URL and checking permitted retrieval sources..."):
            result = analyze_product_url(url_input)
        st.session_state["last_adapter_result"] = result

        if result.status == RetrievalStatus.SUCCESS and result.reviews:
            analyzer = get_cached_analyzer()
            output = run_sentiment_pipeline(
                raw_reviews=result.reviews,
                product_name=result.product_name,
                platform_name=result.platform,
                product_url=result.product_url,
                external_id=result.product_id,
                source_type=result.source_type,
                source_detail=result.source_detail,
                analyzer=analyzer,
                persist=True,
            )
            st.session_state["active_analysis_id"] = output.analysis_id
            st.success(f"Analyzed {output.summary['total_reviews']} reviews for {result.product_name}!")
            navigate_to("dashboard")
        else:
            st.session_state["prefill_product_name"] = result.product_name
            st.session_state["prefill_platform_name"] = (
                result.platform if result.platform != "Unknown" else "Amazon India"
            )
            if result.status in {RetrievalStatus.INVALID_URL, RetrievalStatus.UNSUPPORTED_PLATFORM}:
                st.error(result.message)
            else:
                st.warning(
                    f"{result.message} Use **Analyze Product** to upload a CSV or paste reviews for this product."
                )
                if st.button("Open Analyze Product (Upload CSV / Paste Reviews)", key="home_go_analyze"):
                    navigate_to("analyze")

    st.divider()
    st.subheader("Explore Sample Product Datasets")
    st.caption(
        "Want to test the analytics immediately? Run the real Hugging Face sentiment model on a clearly labeled sample dataset."
    )

    sample_products = list_sample_products()
    if sample_products:
        cols = st.columns(min(3, len(sample_products)))
        for idx, item in enumerate(sample_products):
            with cols[idx % len(cols)]:
                st.markdown(
                    f"""
                    <div class="section-card">
                        <div style="font-size:0.8rem; color:#6366F1; font-weight:600;">{html.escape(item['platform_name'])}</div>
                        <div style="font-size:1.05rem; font-weight:700; margin:0.2rem 0;">{html.escape(item['product_name'])}</div>
                        <div style="font-size:0.85rem; opacity:0.8;">{html.escape(item['review_count'])} sample reviews (English + Hinglish)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Analyze Sample",
                    key=f"home_sample_{idx}",
                    use_container_width=True,
                ):
                    raw = load_sample_reviews(item["product_name"])
                    analyzer = get_cached_analyzer()
                    output = run_sentiment_pipeline(
                        raw_reviews=raw,
                        product_name=item["product_name"],
                        platform_name=item["platform_name"],
                        source_type="sample_dataset",
                        source_detail="Built-in Labeled Sample Dataset",
                        analyzer=analyzer,
                        persist=True,
                    )
                    st.session_state["active_analysis_id"] = output.analysis_id
                    navigate_to("dashboard")

    st.divider()
    st.subheader("Recent Analysis History")
    history = list_analysis_history(limit=8)
    if not history:
        st.info("No analyses saved yet. Paste a product URL, upload a CSV, or run a sample dataset above.")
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
