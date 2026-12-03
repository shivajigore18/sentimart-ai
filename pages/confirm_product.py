"""Product Confirmation page: verifies identified product before review retrieval & NLP."""

from __future__ import annotations

import html

import streamlit as st

from services.base_adapter import RetrievalStatus
from services.providers.base import (
    UNVERIFIED_PRODUCT_NAME,
    ProductMetadata,
    ProviderReviewResult,
)
from services.providers.registry import retrieve_product_reviews
from utils.import_ui import (
    _best_usable_product_name,
    render_restricted_fallback_panel,
    run_and_open_dashboard,
    sync_prefill_from_result,
)
from utils.ui_helpers import BG_CARD, BORDER_SUBTLE, TEXT_PRIMARY, TEXT_SECONDARY, navigate_to


def render() -> None:
    """Render the mandatory Product Identification & Confirmation screen."""
    st.title("Confirm Product")
    st.caption(
        "Verify the identified marketplace product details below before starting review retrieval and sentiment analysis."
    )

    meta: ProductMetadata | None = st.session_state.get("pending_product_metadata")
    if meta is None:
        st.info(
            "No pending product URL to confirm. Submit an Amazon India, Flipkart, or Meesho URL from **Home** or **Analyze Product** first."
        )
        c1, c2 = st.columns(2)
        if c1.button("Go to Home", type="primary", use_container_width=True, key="conf_empty_home"):
            navigate_to("home")
        if c2.button("Go to Analyze Product", use_container_width=True, key="conf_empty_ana"):
            navigate_to("analyze")
        return

    col_img, col_info = st.columns([1.15, 2.35], gap="large")

    with col_img:
        if meta.product_image_url:
            st.image(meta.product_image_url, use_container_width=True)
        else:
            st.markdown(
                f"""
                <div style="background:{BG_CARD}; border:1px solid {BORDER_SUBTLE}; border-radius:12px;
                            padding:2.5rem 1rem; text-align:center; color:{TEXT_SECONDARY};">
                    <div style="font-size:2rem; margin-bottom:0.5rem;">🛍️</div>
                    <div style="font-size:0.9rem; font-weight:600; color:{TEXT_PRIMARY};">{html.escape(meta.platform)}</div>
                    <div style="font-size:0.8rem; margin-top:0.3rem;">No product image available from permitted metadata</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_info:
        verified_badge = (
            '<span class="source-pill">Verified Marketplace Metadata</span>'
            if meta.metadata_verified
            else '<span class="source-pill">Metadata Unverified</span>'
        )
        safe_name = html.escape(meta.product_name)
        safe_plat = html.escape(meta.platform)
        safe_pid = html.escape(meta.product_id or "Not detected")
        safe_url = html.escape(meta.product_url)
        safe_prov = html.escape(meta.source_provider or "Public Check")

        st.markdown(
            f"""
            <div class="confirm-card">
                <div style="margin-bottom:0.55rem;">{verified_badge}</div>
                <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.06em; color:{TEXT_SECONDARY};">
                    Exact Product Name
                </div>
                <div style="font-size:1.35rem; font-weight:700; color:{TEXT_PRIMARY}; margin-bottom:0.85rem;">
                    {safe_name}
                </div>
                <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap:0.6rem; font-size:0.9rem;">
                    <div><span style="color:{TEXT_SECONDARY};">Marketplace:</span><br><b>{safe_plat}</b></div>
                    <div><span style="color:{TEXT_SECONDARY};">Product ID:</span><br><code>{safe_pid}</code></div>
                    <div><span style="color:{TEXT_SECONDARY};">Metadata Source:</span><br><b>{safe_prov}</b></div>
                </div>
                <div style="margin-top:0.8rem; font-size:0.84rem; word-break:break-all;">
                    <span style="color:{TEXT_SECONDARY};">Submitted Product URL:</span><br>
                    <code>{safe_url}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not meta.metadata_verified:
            st.warning(
                f"**{UNVERIFIED_PRODUCT_NAME}**: {meta.message or 'Automated metadata check was restricted by the marketplace.'}"
            )
            if meta.url_slug_hint:
                st.caption(
                    f"Unverified URL slug hint (from link path only, not verified title): **{meta.url_slug_hint}**"
                )

    st.markdown("### Is this the correct product?")
    btn_col1, btn_col2, _ = st.columns([1.2, 1.2, 1.6])

    if btn_col1.button(
        "Confirm Product",
        type="primary",
        use_container_width=True,
        key="btn_confirm_product",
    ):
        with st.spinner("Product confirmed. Checking authorized review providers..."):
            review_res = retrieve_product_reviews(meta)

        st.session_state["confirmed_fallback_result"] = review_res
        st.session_state["last_adapter_result"] = review_res
        sync_prefill_from_result(meta)

        if review_res.status == RetrievalStatus.SUCCESS and review_res.reviews:
            final_name = review_res.product_name or _best_usable_product_name(
                meta.product_name, meta.platform, meta.url_slug_hint
            )
            run_and_open_dashboard(
                raw_reviews=review_res.reviews,
                product_name=final_name,
                platform_name=meta.platform,
                product_url=meta.product_url,
                external_id=meta.product_id,
                source_type=review_res.source_type,
                source_detail=review_res.source_detail,
            )

    if btn_col2.button(
        "Change Product",
        type="secondary",
        use_container_width=True,
        key="btn_change_product",
    ):
        st.session_state.pop("pending_product_metadata", None)
        st.session_state.pop("confirmed_fallback_result", None)
        st.session_state.pop("last_adapter_result", None)
        st.session_state["pending_url"] = ""
        navigate_to("analyze")

    fallback_res: ProviderReviewResult | None = st.session_state.get("confirmed_fallback_result")
    if fallback_res is not None and fallback_res.status != RetrievalStatus.SUCCESS:
        st.divider()
        usable_name = _best_usable_product_name(
            meta.product_name, meta.platform, meta.url_slug_hint
        )
        render_restricted_fallback_panel(
            fallback_res,
            key_prefix="confirm",
            product_name_override=usable_name,
            platform_override=meta.platform,
            product_url_override=meta.product_url,
            product_id_override=meta.product_id,
        )
