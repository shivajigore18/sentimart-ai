"""Analyze Product page: URL validation/retrieval, CSV upload, manual paste, sample data."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.analysis import run_sentiment_pipeline
from services.base_adapter import RetrievalStatus
from services.review_processor import (
    analyze_product_url,
    get_csv_template_bytes,
    list_sample_products,
    load_sample_reviews,
    parse_manual_reviews,
    parse_uploaded_csv,
)
from utils.ui_helpers import get_cached_analyzer, navigate_to

PLATFORMS = ["Amazon India", "Flipkart", "Meesho", "Other / Custom"]


def render() -> None:
    """Render the Analyze Product ingestion workflow page."""
    st.title("Analyze Product Reviews")
    st.caption(
        "Retrieve permitted reviews via URL/authorized feed, upload a CSV dataset, "
        "paste multiple reviews manually, or inspect a sample dataset."
    )

    tab_url, tab_csv, tab_manual, tab_sample = st.tabs(
        [
            "1. Product URL",
            "2. Upload CSV",
            "3. Paste Reviews",
            "4. Sample Dataset",
        ]
    )

    with tab_url:
        st.markdown("#### Paste E-Commerce Product URL")
        st.info(
            "Supports **Amazon India** (`amazon.in`), **Flipkart** (`flipkart.com`), and **Meesho** (`meesho.com`). "
            "If automated review retrieval is restricted by the platform, switch to the **Upload CSV** or **Paste Reviews** tab — your detected product metadata will carry over automatically."
        )

        url_val = st.text_input(
            "Product URL",
            value=st.session_state.get("pending_url", ""),
            placeholder="https://www.amazon.in/dp/B09XS7JWHH",
            key="analyze_url_input",
        )
        if st.button("Check URL & Retrieve Reviews", type="primary", key="btn_check_url"):
            st.session_state["pending_url"] = url_val.strip()
            with st.spinner("Validating URL and querying permitted sources..."):
                res = analyze_product_url(url_val)
            st.session_state["last_adapter_result"] = res

            if res.status == RetrievalStatus.SUCCESS and res.reviews:
                analyzer = get_cached_analyzer()
                output = run_sentiment_pipeline(
                    raw_reviews=res.reviews,
                    product_name=res.product_name,
                    platform_name=res.platform,
                    product_url=res.product_url,
                    external_id=res.product_id,
                    source_type=res.source_type,
                    source_detail=res.source_detail,
                    analyzer=analyzer,
                    persist=True,
                )
                st.session_state["active_analysis_id"] = output.analysis_id
                st.success(
                    f"Retrieved and analyzed {output.summary['total_reviews']} reviews for **{res.product_name}**!"
                )
                if st.button("Open Sentiment Dashboard", key="goto_dash_url"):
                    navigate_to("dashboard")
            elif res.status in {RetrievalStatus.INVALID_URL, RetrievalStatus.UNSUPPORTED_PLATFORM}:
                st.error(res.message)
            else:
                if res.product_name:
                    st.session_state["prefill_product_name"] = res.product_name
                if res.platform and res.platform != "Unknown":
                    st.session_state["prefill_platform_name"] = res.platform
                st.warning(f"**{res.status.value.replace('_', ' ').title()}**: {res.message}")
                if res.product_id:
                    st.caption(f"Extracted Product ID: `{res.product_id}` | Platform: `{res.platform}`")

        last_res = st.session_state.get("last_adapter_result")
        if last_res is not None and last_res.status != RetrievalStatus.SUCCESS:
            with st.expander("Last URL Check Details", expanded=False):
                st.write(
                    {
                        "status": last_res.status.value,
                        "platform": last_res.platform,
                        "product_id": last_res.product_id,
                        "product_name": last_res.product_name,
                        "http_status": last_res.http_status,
                        "message": last_res.message,
                    }
                )

    with tab_csv:
        st.markdown("#### Upload Customer Reviews CSV")
        col_dl, _ = st.columns([1.4, 2.6])
        with col_dl:
            st.download_button(
                "Download Sample CSV Template",
                data=get_csv_template_bytes(),
                file_name="review_template.csv",
                mime="text/csv",
                use_container_width=True,
            )

        c1, c2 = st.columns(2)
        default_prod = c1.text_input(
            "Product Name (used if CSV has no product column)",
            value=st.session_state.get("prefill_product_name", "Custom Product"),
            key="csv_prod_name",
        )
        pref_plat = st.session_state.get("prefill_platform_name", "Amazon India")
        plat_idx = PLATFORMS.index(pref_plat) if pref_plat in PLATFORMS else 0
        default_plat = c2.selectbox("Platform", PLATFORMS, index=plat_idx, key="csv_plat")

        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Supports columns like review_title, review_description/review/text, rating, review_date.",
        )
        if uploaded_file is not None:
            try:
                raw_reviews, meta = parse_uploaded_csv(
                    uploaded_file,
                    default_product_name=default_prod,
                    default_platform=default_plat,
                )
                st.success(f"Parsed **{len(raw_reviews)}** valid reviews from `{uploaded_file.name}`.")
                preview_df = pd.DataFrame(
                    [
                        {
                            "Title": r.review_title,
                            "Description": r.review_description[:120],
                            "Rating": r.rating,
                            "Date": r.review_date,
                            "Product": r.product_name,
                            "Platform": r.platform_name,
                        }
                        for r in raw_reviews[:5]
                    ]
                )
                st.dataframe(preview_df, use_container_width=True, hide_index=True)

                if st.button("Run Sentiment Analysis on CSV", type="primary", key="btn_run_csv"):
                    analyzer = get_cached_analyzer()
                    with st.spinner("Running NLP preprocessing and multilingual sentiment classification..."):
                        output = run_sentiment_pipeline(
                            raw_reviews=raw_reviews,
                            product_name=raw_reviews[0].product_name,
                            platform_name=raw_reviews[0].platform_name,
                            product_url=st.session_state.get("pending_url", ""),
                            source_type="csv_upload",
                            source_detail=f"CSV Upload ({uploaded_file.name})",
                            analyzer=analyzer,
                            persist=True,
                        )
                    st.session_state["active_analysis_id"] = output.analysis_id
                    navigate_to("dashboard")
            except Exception as exc:
                st.error(f"Could not parse CSV: {exc}")

    with tab_manual:
        st.markdown("#### Paste Multiple Customer Reviews")
        st.caption(
            "Separate reviews with a blank line or `---`. Optional rating prefixes like `[5] Great sound!` or `2★ | Mic is weak` are automatically detected."
        )
        c1, c2 = st.columns(2)
        man_prod = c1.text_input(
            "Product Name",
            value=st.session_state.get("prefill_product_name", "Wireless Earbuds Pro"),
            key="man_prod_name",
        )
        pref_plat = st.session_state.get("prefill_platform_name", "Flipkart")
        man_idx = PLATFORMS.index(pref_plat) if pref_plat in PLATFORMS else 1
        man_plat = c2.selectbox("Platform", PLATFORMS, index=man_idx, key="man_plat")

        pasted_text = st.text_area(
            "Customer Reviews",
            height=220,
            placeholder=(
                "[5] Superb battery backup and crisp audio! 😊\n"
                "---\n"
                "[3] Build quality is average for the price.\n"
                "---\n"
                "[1] Left earbud stopped working after 4 days. Waste of money."
            ),
            key="manual_reviews_area",
        )
        if st.button("Analyze Pasted Reviews", type="primary", key="btn_run_manual"):
            try:
                raw_reviews = parse_manual_reviews(
                    pasted_text, product_name=man_prod, platform_name=man_plat
                )
                analyzer = get_cached_analyzer()
                with st.spinner("Analyzing pasted reviews..."):
                    output = run_sentiment_pipeline(
                        raw_reviews=raw_reviews,
                        product_name=man_prod,
                        platform_name=man_plat,
                        product_url=st.session_state.get("pending_url", ""),
                        source_type="manual_paste",
                        source_detail="Manual Multi-Review Paste",
                        analyzer=analyzer,
                        persist=True,
                    )
                st.session_state["active_analysis_id"] = output.analysis_id
                navigate_to("dashboard")
            except Exception as exc:
                st.error(str(exc))

    with tab_sample:
        st.markdown("#### Built-in Labeled Sample Datasets")
        st.caption(
            "Clearly labeled demonstration datasets from `data/sample_reviews.csv` (never misrepresented as live scraped data)."
        )
        samples = list_sample_products()
        if not samples:
            st.warning("Sample dataset file not found.")
            return

        options = {
            f"{s['product_name']} ({s['platform_name']} — {s['review_count']} reviews)": s
            for s in samples
        }
        chosen_label = st.selectbox("Select a sample product", list(options.keys()))
        chosen = options[chosen_label]

        if st.button("Analyze Selected Sample Product", type="primary", key="btn_run_sample"):
            raw = load_sample_reviews(chosen["product_name"])
            analyzer = get_cached_analyzer()
            with st.spinner("Running Transformer sentiment model on sample dataset..."):
                output = run_sentiment_pipeline(
                    raw_reviews=raw,
                    product_name=chosen["product_name"],
                    platform_name=chosen["platform_name"],
                    source_type="sample_dataset",
                    source_detail="Built-in Labeled Sample Dataset",
                    analyzer=analyzer,
                    persist=True,
                )
            st.session_state["active_analysis_id"] = output.analysis_id
            navigate_to("dashboard")
