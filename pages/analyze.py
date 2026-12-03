"""Analyze Product page: URL validation/retrieval, CSV upload, manual paste, demo sample."""

from __future__ import annotations

import streamlit as st

from services.base_adapter import RetrievalStatus
from services.review_processor import analyze_product_url
from utils.import_ui import (
    render_csv_import_block,
    render_manual_import_block,
    render_restricted_fallback_panel,
    render_sample_demo_block,
    run_and_open_dashboard,
    sync_prefill_from_result,
)


def render() -> None:
    """Render the Analyze Product ingestion workflow page."""
    st.title("Analyze Product Reviews")
    st.caption(
        "Retrieve permitted reviews via URL/authorized feed, upload a CSV dataset, "
        "paste multiple reviews manually, or inspect a clearly labeled demo sample dataset."
    )

    tab_url, tab_csv, tab_manual, tab_sample = st.tabs(
        [
            "1. Product URL",
            "2. Upload CSV",
            "3. Paste Reviews",
            "4. Demo / Sample Reviews",
        ]
    )

    with tab_url:
        st.markdown("#### Paste E-Commerce Product URL")
        st.info(
            "Supports **Amazon India** (`amazon.in`, `amzn.in`), **Flipkart** (`flipkart.com`, `dl.flipkart.com`), and **Meesho** (`meesho.com`). "
            "If automated review retrieval is blocked (CAPTCHA, bot verification, or HTTP 429), an inline CSV / Manual Review workflow opens immediately with your detected product name and platform."
        )

        url_val = st.text_input(
            "Product URL",
            value=st.session_state.get("pending_url", ""),
            placeholder="https://www.amazon.in/dp/B09XS7JWHH  or  https://dl.flipkart.com/s/...",
            key="analyze_url_input",
        )
        if st.button("Check URL & Retrieve Reviews", type="primary", key="btn_check_url"):
            st.session_state["pending_url"] = url_val.strip()
            with st.spinner("Validating URL and checking permitted retrieval sources..."):
                res = analyze_product_url(url_val)
            st.session_state["last_adapter_result"] = res

            if res.status == RetrievalStatus.SUCCESS and res.reviews:
                run_and_open_dashboard(
                    raw_reviews=res.reviews,
                    product_name=res.product_name,
                    platform_name=res.platform,
                    product_url=res.product_url,
                    external_id=res.product_id,
                    source_type=res.source_type,
                    source_detail=res.source_detail,
                )
            elif res.status in {RetrievalStatus.INVALID_URL, RetrievalStatus.UNSUPPORTED_PLATFORM}:
                st.error(res.message)
            else:
                sync_prefill_from_result(res)

        last_res = st.session_state.get("last_adapter_result")
        if last_res is not None and last_res.status not in {
            RetrievalStatus.SUCCESS,
            RetrievalStatus.INVALID_URL,
            RetrievalStatus.UNSUPPORTED_PLATFORM,
        }:
            render_restricted_fallback_panel(last_res, key_prefix="url")

    with tab_csv:
        st.markdown("#### Upload Customer Reviews CSV")
        render_csv_import_block(
            key_prefix="tab_csv",
            default_product=st.session_state.get("prefill_product_name", "Custom Product"),
            default_platform=st.session_state.get("prefill_platform_name", "Amazon India"),
            product_url=st.session_state.get("pending_url", ""),
            auto_analyze_on_upload=True,
        )

    with tab_manual:
        st.markdown("#### Paste Multiple Customer Reviews")
        render_manual_import_block(
            key_prefix="tab_man",
            default_product=st.session_state.get("prefill_product_name", "Wireless Earbuds Pro"),
            default_platform=st.session_state.get("prefill_platform_name", "Flipkart"),
            product_url=st.session_state.get("pending_url", ""),
        )

    with tab_sample:
        st.markdown("#### Demo / Sample Reviews (Testing Only)")
        render_sample_demo_block(key_prefix="tab_demo")
