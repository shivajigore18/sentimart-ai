"""Analyze Product page: URL identification -> Confirm, CSV upload, manual paste, demo sample."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.base_adapter import RetrievalStatus
from services.providers.registry import identify_product_metadata, list_provider_statuses
from utils.import_ui import (
    render_csv_import_block,
    render_manual_import_block,
    render_sample_demo_block,
    sync_prefill_from_result,
)
from utils.ui_helpers import navigate_to


def render() -> None:
    """Render the Analyze Product ingestion workflow page."""
    st.title("Analyze Product Reviews")
    st.caption(
        "Identify and confirm a product URL, upload a CSV dataset, "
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
            "Submitting a URL opens the **Product Confirmation** screen first so you can verify the exact product before retrieval and sentiment analysis."
        )

        url_val = st.text_input(
            "Product URL",
            value=st.session_state.get("pending_url", ""),
            placeholder="https://www.amazon.in/dp/B09XS7JWHH  or  https://dl.flipkart.com/s/...",
            key="analyze_url_input",
        )
        if st.button("Identify Product & Continue", type="primary", key="btn_check_url"):
            st.session_state["pending_url"] = url_val.strip()
            with st.spinner("Detecting marketplace and extracting product metadata..."):
                meta = identify_product_metadata(url_val)

            if meta.status in {RetrievalStatus.INVALID_URL, RetrievalStatus.UNSUPPORTED_PLATFORM}:
                st.error(meta.message)
            else:
                st.session_state["pending_product_metadata"] = meta
                st.session_state.pop("confirmed_fallback_result", None)
                sync_prefill_from_result(meta)
                navigate_to("confirm")

        with st.expander("Configured ReviewProvider Status (Optional API Keys)", expanded=False):
            st.caption(
                "No paid API keys are required to use Sentimart AI. Optional provider keys can be added in `.env` or Streamlit Secrets."
            )
            prov_df = pd.DataFrame(list_provider_statuses())
            st.dataframe(prov_df, use_container_width=True, hide_index=True)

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
