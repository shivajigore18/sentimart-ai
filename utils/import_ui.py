"""Shared UI components for CSV upload, manual review paste, demo samples, and fallback."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.analysis import AnalysisOutput, run_sentiment_pipeline
from services.base_adapter import AdapterResult, RawReview, RetrievalStatus
from services.providers.base import (
    UNVERIFIED_PRODUCT_NAME,
    ProductMetadata,
    ProviderReviewResult,
)
from services.review_processor import (
    get_csv_template_bytes,
    list_sample_products,
    load_sample_reviews,
    parse_manual_reviews,
    parse_uploaded_csv,
)
from utils.ui_helpers import get_cached_analyzer, navigate_to, render_kpi_cards

PLATFORMS = ["Amazon India", "Flipkart", "Meesho", "Other / Custom"]


def _best_usable_product_name(
    product_name: str, platform: str, url_slug_hint: str = ""
) -> str:
    """Return a clean editable default name without ever showing an unverified code."""
    cleaned = (product_name or "").strip()
    if cleaned and cleaned != UNVERIFIED_PRODUCT_NAME:
        return cleaned
    if url_slug_hint:
        return url_slug_hint
    return f"{platform} Product" if platform and platform != "Unknown" else "Custom Product"


def sync_prefill_from_result(result: AdapterResult | ProductMetadata) -> None:
    """Sync detected product metadata across session state and import widget keys."""
    if isinstance(result, ProductMetadata):
        prod = _best_usable_product_name(
            result.product_name, result.platform, result.url_slug_hint
        )
    else:
        prod = (result.product_name or "").strip()
    plat = result.platform if result.platform in PLATFORMS else "Other / Custom"

    if prod:
        st.session_state["prefill_product_name"] = prod
    st.session_state["prefill_platform_name"] = plat

    for prefix in ("confirm_fb_csv", "home_fb_csv", "url_fb_csv", "tab_csv"):
        if prod:
            st.session_state[f"{prefix}_prod_name"] = prod
        st.session_state[f"{prefix}_plat"] = plat

    for prefix in ("confirm_fb_man", "home_fb_man", "url_fb_man", "tab_man"):
        if prod:
            st.session_state[f"{prefix}_man_prod"] = prod
        st.session_state[f"{prefix}_man_plat"] = plat


def run_and_open_dashboard(
    raw_reviews: list[RawReview],
    product_name: str,
    platform_name: str,
    source_type: str,
    source_detail: str,
    product_url: str = "",
    external_id: str | None = None,
) -> AnalysisOutput:
    """Execute sentiment pipeline, persist to SQLite, render summary, and open Dashboard."""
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
    st.session_state.pop("last_adapter_result", None)
    st.success(
        f"Completed sentiment analysis for **{output.summary['product_name']}** "
        f"({output.summary['total_reviews']} reviews · Score: {output.summary['overall_sentiment_score']:.1f}/100)."
    )
    render_kpi_cards(output.summary)
    navigate_to("dashboard")
    return output


def render_csv_import_block(
    key_prefix: str,
    default_product: str,
    default_platform: str,
    product_url: str = "",
    external_id: str | None = None,
    auto_analyze_on_upload: bool = True,
) -> None:
    """Render CSV template download, upload widget, and automatic/manual pipeline trigger."""
    col_dl, col_auto = st.columns([1.7, 2.3])
    with col_dl:
        st.download_button(
            "Download CSV Template (review_title, review_text, rating, review_date)",
            data=get_csv_template_bytes(),
            file_name="review_template.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{key_prefix}_dl_tpl",
        )
    with col_auto:
        auto_run = st.checkbox(
            "Automatically run sentiment analysis upon CSV upload",
            value=auto_analyze_on_upload,
            key=f"{key_prefix}_auto_run",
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
        "Upload CSV file containing customer reviews",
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

            file_sig = f"{key_prefix}:{uploaded_file.name}:{getattr(uploaded_file, 'size', len(raw_reviews))}"
            already_ran = st.session_state.get("_last_auto_csv_sig") == file_sig

            if auto_run and not already_ran:
                st.session_state["_last_auto_csv_sig"] = file_sig
                run_and_open_dashboard(
                    raw_reviews=raw_reviews,
                    product_name=raw_reviews[0].product_name,
                    platform_name=raw_reviews[0].platform_name,
                    product_url=product_url,
                    external_id=external_id,
                    source_type="csv_upload",
                    source_detail=f"CSV Upload ({uploaded_file.name})",
                )
            elif st.button(
                "Run Sentiment Analysis on CSV",
                type="primary",
                key=f"{key_prefix}_run_btn",
            ):
                run_and_open_dashboard(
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


def render_manual_import_block(
    key_prefix: str,
    default_product: str,
    default_platform: str,
    product_url: str = "",
    external_id: str | None = None,
) -> None:
    """Render manual multi-review paste block preserving product/platform attribution."""
    st.caption(
        "Paste multiple reviews separated by a blank line or `---`. "
        "Optional rating prefixes like `[5] Great sound!` or `2★ | Mic is weak` are automatically detected."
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
        height=190,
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
            run_and_open_dashboard(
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


def render_sample_demo_block(key_prefix: str) -> None:
    """Render a clearly labeled Demo / Sample Reviews section strictly separated from live URLs."""
    st.info(
        "**Demo / Sample Reviews (Testing Only)**: These built-in datasets come from `data/sample_reviews.csv` "
        "so you can test the ML model and dashboard charts. They are **never** presented as live customer reviews for a confirmed URL."
    )
    samples = list_sample_products()
    if not samples:
        st.warning("Sample dataset file not found.")
        return

    options = {
        f"[DEMO SAMPLE] {s['product_name']} ({s['platform_name']} — {s['review_count']} reviews)": s
        for s in samples
    }
    chosen_label = st.selectbox(
        "Select a labeled demo sample product",
        list(options.keys()),
        key=f"{key_prefix}_sample_select",
    )
    chosen = options[chosen_label]

    if st.button(
        "Run Sentiment Analysis on Demo Sample",
        type="secondary",
        key=f"{key_prefix}_sample_run",
    ):
        raw = load_sample_reviews(chosen["product_name"])
        run_and_open_dashboard(
            raw_reviews=raw,
            product_name=chosen["product_name"],
            platform_name=chosen["platform_name"],
            source_type="sample_dataset",
            source_detail="Demo Sample Dataset (Testing Only — Not Live Reviews)",
        )


def render_restricted_fallback_panel(
    result: AdapterResult | ProviderReviewResult,
    key_prefix: str,
    product_name_override: str = "",
    platform_override: str = "",
    product_url_override: str = "",
    product_id_override: str | None = None,
) -> None:
    """
    Display a clear explanation when live review retrieval is blocked/unavailable
    and immediately present CSV Upload, Manual Review Paste, and Demo Sample tabs.
    """
    if result.status in {
        RetrievalStatus.SUCCESS,
        RetrievalStatus.INVALID_URL,
        RetrievalStatus.UNSUPPORTED_PLATFORM,
    }:
        return

    status_title = result.status.value.replace("_", " ").title()
    platform_name = platform_override or getattr(result, "platform", "") or "Custom"
    detected_name = _best_usable_product_name(
        product_name_override or getattr(result, "product_name", ""),
        platform_name,
    )
    detected_plat = platform_name if platform_name in PLATFORMS else "Other / Custom"
    resolved_url = product_url_override or getattr(result, "product_url", "")
    resolved_id = (
        product_id_override
        if product_id_override is not None
        else getattr(result, "product_id", None)
    )

    st.warning(
        f"**{status_title} — Live Reviews Could Not Be Retrieved**\n\n"
        f"{result.message}"
    )

    meta_parts = [f"Platform: **{platform_name}**", f"Product: **{detected_name}**"]
    if resolved_id:
        meta_parts.append(f"Product ID: `{resolved_id}`")
    if result.http_status:
        meta_parts.append(f"HTTP: `{result.http_status}`")
    if result.retry_after_seconds is not None:
        meta_parts.append(f"Retry-After: `{result.retry_after_seconds}s`")
    st.caption(" | ".join(meta_parts))

    st.markdown(
        f"#### Supply Reviews for **{detected_name}** ({platform_name})"
    )
    tab_csv, tab_manual, tab_demo = st.tabs(
        [
            "Upload CSV (Auto-Analyzes)",
            "Paste Reviews Manually",
            "Demo / Sample Reviews (Testing Only)",
        ]
    )
    with tab_csv:
        render_csv_import_block(
            key_prefix=f"{key_prefix}_fb_csv",
            default_product=detected_name,
            default_platform=detected_plat,
            product_url=resolved_url,
            external_id=resolved_id,
            auto_analyze_on_upload=True,
        )
    with tab_manual:
        render_manual_import_block(
            key_prefix=f"{key_prefix}_fb_man",
            default_product=detected_name,
            default_platform=detected_plat,
            product_url=resolved_url,
            external_id=resolved_id,
        )
    with tab_demo:
        render_sample_demo_block(key_prefix=f"{key_prefix}_fb_demo")
