"""Analyze Product page: URL validation/retrieval, CSV upload, manual paste, sample data."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.analysis import run_sentiment_pipeline
from services.base_adapter import RawReview, RetrievalStatus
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


def _run_and_open_dashboard(
    raw_reviews: list[RawReview],
    product_name: str,
    platform_name: str,
    source_type: str,
    source_detail: str,
    product_url: str = "",
    external_id: str | None = None,
) -> None:
    """Execute sentiment pipeline, persist to SQLite, and open Dashboard."""
    analyzer = get_cached_analyzer()
    with st.spinner("Running NLP preprocessing and multilingual sentiment classification..."):
        output = run_sentiment_pipeline(
            raw_reviews=raw_reviews,
            product_name=product_name,
            platform_name=platform_name,
            product_url=product_url,
            external_id=external_id,
            source_type=source_type,
            source_detail=source_detail,
            analyzer=analyzer,
            persist=True,
        )
    st.session_state["active_analysis_id"] = output.analysis_id
    navigate_to("dashboard")


def _render_csv_import_block(
    key_prefix: str,
    default_product: str,
    default_platform: str,
    product_url: str = "",
    external_id: str | None = None,
) -> None:
    """Shared CSV template + upload + preview + analysis runner."""
    col_dl, _ = st.columns([1.6, 2.4])
    with col_dl:
        st.download_button(
            "Download CSV Template (review_title, review_text, rating, review_date)",
            data=get_csv_template_bytes(),
            file_name="review_template.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{key_prefix}_dl_tpl",
        )

    c1, c2 = st.columns(2)
    prod_name = c1.text_input(
        "Product Name (used if CSV has no product column)",
        value=default_product,
        key=f"{key_prefix}_prod_name",
    )
    plat_idx = PLATFORMS.index(default_platform) if default_platform in PLATFORMS else 0
    plat_name = c2.selectbox("Platform", PLATFORMS, index=plat_idx, key=f"{key_prefix}_plat")

    uploaded_file = st.file_uploader(
        "Choose a CSV file containing customer reviews",
        type=["csv"],
        help="Supports columns such as review_title, review_text / review_description / review, rating, review_date.",
        key=f"{key_prefix}_uploader",
    )
    if uploaded_file is not None:
        try:
            raw_reviews, _ = parse_uploaded_csv(
                uploaded_file,
                default_product_name=prod_name,
                default_platform=plat_name,
            )
            st.success(
                f"Parsed **{len(raw_reviews)}** valid reviews from `{uploaded_file.name}` "
                f"for **{raw_reviews[0].product_name}** ({raw_reviews[0].platform_name})."
            )
            preview_df = pd.DataFrame(
                [
                    {
                        "Title": r.review_title,
                        "Review": r.review_description[:120],
                        "Rating": r.rating,
                        "Date": r.review_date,
                        "Product": r.product_name,
                        "Platform": r.platform_name,
                    }
                    for r in raw_reviews[:5]
                ]
            )
            st.dataframe(preview_df, use_container_width=True, hide_index=True)

            if st.button(
                "Run Sentiment Analysis on CSV",
                type="primary",
                key=f"{key_prefix}_run_btn",
            ):
                _run_and_open_dashboard(
                    raw_reviews=raw_reviews,
                    product_name=raw_reviews[0].product_name,
                    platform_name=raw_reviews[0].platform_name,
                    product_url=product_url,
                    external_id=external_id,
                    source_type="csv_upload",
                    source_detail=f"CSV Upload ({uploaded_file.name})",
                )
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")


def _render_manual_import_block(
    key_prefix: str,
    default_product: str,
    default_platform: str,
    product_url: str = "",
    external_id: str | None = None,
) -> None:
    """Shared manual multi-review paste block preserving product/platform attribution."""
    st.caption(
        "Separate reviews with a blank line or `---`. Optional rating prefixes like `[5] Great sound!` or `2★ | Mic is weak` are automatically detected."
    )
    c1, c2 = st.columns(2)
    man_prod = c1.text_input(
        "Product Name",
        value=default_product,
        key=f"{key_prefix}_man_prod",
    )
    man_idx = PLATFORMS.index(default_platform) if default_platform in PLATFORMS else 1
    man_plat = c2.selectbox("Platform", PLATFORMS, index=man_idx, key=f"{key_prefix}_man_plat")

    pasted_text = st.text_area(
        "Customer Reviews",
        height=200,
        placeholder=(
            "[5] Superb battery backup and crisp audio! 😊\n"
            "---\n"
            "[3] Build quality is average for the price.\n"
            "---\n"
            "[1] Left earbud stopped working after 4 days. Waste of money."
        ),
        key=f"{key_prefix}_man_area",
    )
    if st.button("Analyze Pasted Reviews", type="primary", key=f"{key_prefix}_man_run"):
        try:
            raw_reviews = parse_manual_reviews(
                pasted_text, product_name=man_prod, platform_name=man_plat
            )
            _run_and_open_dashboard(
                raw_reviews=raw_reviews,
                product_name=man_prod,
                platform_name=man_plat,
                product_url=product_url,
                external_id=external_id,
                source_type="manual_paste",
                source_detail="Manual Multi-Review Paste",
            )
        except Exception as exc:
            st.error(str(exc))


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
            "If automated review retrieval is restricted or rate-limited (e.g., HTTP 429), an inline CSV / Manual Review importer opens automatically with your detected product details."
        )

        url_val = st.text_input(
            "Product URL",
            value=st.session_state.get("pending_url", ""),
            placeholder="https://www.flipkart.com/noise-watch/p/itm123?pid=SMWXYZ",
            key="analyze_url_input",
        )
        if st.button("Check URL & Retrieve Reviews", type="primary", key="btn_check_url"):
            st.session_state["pending_url"] = url_val.strip()
            with st.spinner("Validating URL and checking permitted retrieval sources..."):
                res = analyze_product_url(url_val)
            st.session_state["last_adapter_result"] = res

            if res.status == RetrievalStatus.SUCCESS and res.reviews:
                _run_and_open_dashboard(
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
                if res.product_name:
                    st.session_state["prefill_product_name"] = res.product_name
                if res.platform and res.platform != "Unknown":
                    st.session_state["prefill_platform_name"] = res.platform

        last_res = st.session_state.get("last_adapter_result")
        if last_res is not None and last_res.status not in {
            RetrievalStatus.SUCCESS,
            RetrievalStatus.INVALID_URL,
            RetrievalStatus.UNSUPPORTED_PLATFORM,
        }:
            status_title = last_res.status.value.replace("_", " ").title()
            st.warning(f"**{status_title}**: {last_res.message}")
            meta_parts = [f"Platform: `{last_res.platform}`"]
            if last_res.product_id:
                meta_parts.append(f"Product ID: `{last_res.product_id}`")
            if last_res.product_name:
                meta_parts.append(f"Detected Product: **{last_res.product_name}**")
            if last_res.retry_after_seconds is not None:
                meta_parts.append(f"Retry-After: `{last_res.retry_after_seconds}s`")
            st.caption(" | ".join(meta_parts))

            with st.expander("Last URL Check Details", expanded=False):
                st.write(
                    {
                        "status": last_res.status.value,
                        "platform": last_res.platform,
                        "product_id": last_res.product_id,
                        "product_name": last_res.product_name,
                        "http_status": last_res.http_status,
                        "retry_after_seconds": last_res.retry_after_seconds,
                        "message": last_res.message,
                    }
                )

            st.markdown("---")
            st.markdown(
                f"#### Continue Analysis for {last_res.platform} via Permitted Import"
            )
            fb_csv, fb_manual = st.tabs(
                [f"Upload {last_res.platform} CSV", f"Paste {last_res.platform} Reviews"]
            )
            fallback_prod = last_res.product_name or f"{last_res.platform} Product"
            fallback_plat = (
                last_res.platform if last_res.platform in PLATFORMS else "Other / Custom"
            )
            with fb_csv:
                _render_csv_import_block(
                    key_prefix="url_fb_csv",
                    default_product=fallback_prod,
                    default_platform=fallback_plat,
                    product_url=last_res.product_url,
                    external_id=last_res.product_id,
                )
            with fb_manual:
                _render_manual_import_block(
                    key_prefix="url_fb_man",
                    default_product=fallback_prod,
                    default_platform=fallback_plat,
                    product_url=last_res.product_url,
                    external_id=last_res.product_id,
                )

    with tab_csv:
        st.markdown("#### Upload Customer Reviews CSV")
        _render_csv_import_block(
            key_prefix="tab_csv",
            default_product=st.session_state.get("prefill_product_name", "Custom Product"),
            default_platform=st.session_state.get("prefill_platform_name", "Amazon India"),
            product_url=st.session_state.get("pending_url", ""),
        )

    with tab_manual:
        st.markdown("#### Paste Multiple Customer Reviews")
        _render_manual_import_block(
            key_prefix="tab_man",
            default_product=st.session_state.get("prefill_product_name", "Wireless Earbuds Pro"),
            default_platform=st.session_state.get("prefill_platform_name", "Flipkart"),
            product_url=st.session_state.get("pending_url", ""),
        )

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
            _run_and_open_dashboard(
                raw_reviews=raw,
                product_name=chosen["product_name"],
                platform_name=chosen["platform_name"],
                source_type="sample_dataset",
                source_detail="Built-in Labeled Sample Dataset",
            )
