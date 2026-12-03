"""Shared Streamlit UI helpers, CSS theming, cached model loader, and KPI components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from database.db import delete_analysis, get_analysis_bundle, init_db, list_analysis_history
from models.sentiment_model import SentimentAnalyzer, get_sentiment_analyzer

SENTIMENT_COLORS: dict[str, str] = {
    "Positive": "#10B981",
    "Neutral": "#F59E0B",
    "Negative": "#EF4444",
}

SOURCE_LABELS: dict[str, str] = {
    "authorized_api": "Authorized API / Feed",
    "public_json_ld": "Public Structured Metadata",
    "public_metadata_only": "Public Metadata Only",
    "csv_upload": "Uploaded CSV File",
    "manual_paste": "Manual Review Paste",
    "sample_dataset": "Sample Demo Dataset",
}


@st.cache_resource(show_spinner="Loading pretrained multilingual sentiment model...")
def get_cached_analyzer() -> SentimentAnalyzer:
    """Load and cache the Hugging Face sentiment model once per server process."""
    analyzer = get_sentiment_analyzer()
    analyzer.load()
    return analyzer


def get_theme_mode() -> str:
    """Return current UI theme ('Light' or 'Dark')."""
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "Light"
    return str(st.session_state["theme_mode"])


def get_plotly_template() -> str:
    """Return matching Plotly template name for active theme."""
    return "plotly_dark" if get_theme_mode() == "Dark" else "plotly_white"


def inject_custom_css() -> None:
    """Inject modern SaaS dashboard CSS supporting Light, Dark, and responsive screens."""
    is_dark = get_theme_mode() == "Dark"
    bg_page = "#0B1120" if is_dark else "#F8FAFC"
    bg_sidebar = "#111827" if is_dark else "#FFFFFF"
    bg_card = "#162033" if is_dark else "#FFFFFF"
    border_col = "#24324B" if is_dark else "#E2E8F0"
    text_main = "#F1F5F9" if is_dark else "#0F172A"
    text_muted = "#94A3B8" if is_dark else "#475569"
    pill_bg = "rgba(99, 102, 241, 0.22)" if is_dark else "rgba(79, 70, 229, 0.10)"
    pill_fg = "#A5B4FC" if is_dark else "#4338CA"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg_page};
            color: {text_main};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border_col};
        }}
        .block-container {{
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
        }}
        .saas-hero {{
            background: linear-gradient(135deg, #312E81 0%, #4F46E5 55%, #0EA5E9 100%);
            padding: 1.85rem 2rem;
            border-radius: 16px;
            color: #FFFFFF;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 28px rgba(79, 70, 229, 0.22);
        }}
        .saas-hero h1 {{
            margin: 0 0 0.5rem 0;
            font-size: clamp(1.4rem, 2.5vw, 1.95rem);
            font-weight: 700;
            color: #FFFFFF;
        }}
        .saas-hero p {{
            margin: 0;
            font-size: clamp(0.92rem, 1.3vw, 1.02rem);
            color: #E0E7FF;
            line-height: 1.55;
        }}
        .kpi-card {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
            margin-bottom: 0.5rem;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {text_muted};
            font-weight: 600;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: clamp(1.25rem, 2vw, 1.65rem);
            font-weight: 700;
            color: {text_main};
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {text_muted};
            margin-top: 0.25rem;
        }}
        .source-pill {{
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: {pill_bg};
            color: {pill_fg};
            border: 1px solid rgba(99, 102, 241, 0.35);
            margin-right: 0.45rem;
            margin-top: 0.25rem;
        }}
        .section-card {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 1rem;
                padding-right: 1rem;
            }}
            .saas-hero {{
                padding: 1.35rem 1.2rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_source_banner(summary: dict[str, Any]) -> None:
    """Display product metadata and clear review source provenance."""
    source_key = str(summary.get("source_type", ""))
    source_label = SOURCE_LABELS.get(source_key, source_key or "Unknown Source")
    source_detail = html.escape(str(summary.get("source_detail") or source_label))
    model_name = html.escape(str(summary.get("model_name", "Unknown")))
    product_name = html.escape(str(summary.get("product_name", "Product")))
    platform_name = html.escape(str(summary.get("platform_name", "N/A")))
    created_at = html.escape(str(summary.get("created_at", "Just now")))
    dups = int(summary.get("duplicates_removed", 0))
    fallback_note = " (Offline Fallback)" if summary.get("used_fallback") else ""

    st.markdown(
        f"""
        <div class="section-card">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.75rem;">
                <div>
                    <div style="font-size:1.22rem; font-weight:700;">{product_name}</div>
                    <div style="font-size:0.88rem; opacity:0.82; margin-top:0.15rem;">
                        Platform: <b>{platform_name}</b> &nbsp;|&nbsp;
                        Analyzed: {created_at} &nbsp;|&nbsp;
                        Duplicates Removed: <b>{dups}</b>
                    </div>
                </div>
                <div>
                    <span class="source-pill">Source: {source_detail}</span>
                    <span class="source-pill">Model: {model_name}{fallback_note}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(summary: dict[str, Any]) -> None:
    """Render the 6 headline metric cards cleanly across responsive columns."""
    avg_rating = summary.get("average_rating")
    rating_display = f"{avg_rating:.2f} / 5" if avg_rating is not None else "N/A"
    rating_sub = "Customer star rating" if avg_rating is not None else "No star ratings provided"

    score = float(summary.get("overall_sentiment_score", 50.0))
    score_tone = "#10B981" if score >= 65 else ("#EF4444" if score <= 40 else "#F59E0B")

    cards = [
        ("Reviews Analyzed", str(summary.get("total_reviews", 0)), f"Raw input: {summary.get('raw_review_count', 0)}", None),
        ("Positive", f"{summary.get('positive_pct', 0.0):.1f}%", f"{summary.get('positive_count', 0)} reviews", "#10B981"),
        ("Negative", f"{summary.get('negative_pct', 0.0):.1f}%", f"{summary.get('negative_count', 0)} reviews", "#EF4444"),
        ("Neutral", f"{summary.get('neutral_pct', 0.0):.1f}%", f"{summary.get('neutral_count', 0)} reviews", "#F59E0B"),
        ("Avg Star Rating", rating_display, rating_sub, None),
        ("Sentiment Score", f"{score:.1f} / 100", "Model probability index", score_tone),
    ]

    cols = st.columns(6)
    for col, (label, val, sub, accent) in zip(cols, cards):
        color_style = f"color: {accent};" if accent else ""
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value" style="{color_style}">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_history_selector(
    key_prefix: str, allow_delete: bool = False
) -> tuple[dict[str, Any], Any] | None:
    """Render a saved-analysis selector and return the chosen (summary, df) bundle."""
    init_db()
    history = list_analysis_history(limit=50)
    if not history:
        return None

    option_map = {
        f"#{h['analysis_id']} · {h['product_name']} ({h['platform_name']} · {h['total_reviews']} reviews)": h[
            "analysis_id"
        ]
        for h in history
    }
    labels = list(option_map.keys())
    active_id = st.session_state.get("active_analysis_id")
    default_idx = next(
        (i for i, lbl in enumerate(labels) if option_map[lbl] == active_id), 0
    )

    if allow_delete:
        col_sel, col_del = st.columns([4, 1])
        with col_sel:
            selected_label = st.selectbox(
                "Select Saved Analysis",
                labels,
                index=default_idx,
                key=f"{key_prefix}_history_select",
            )
        selected_id = option_map[selected_label]
        with col_del:
            st.write("")
            st.write("")
            if st.button("Delete Run", key=f"{key_prefix}_del_btn", use_container_width=True):
                delete_analysis(selected_id)
                st.session_state.pop("active_analysis_id", None)
                st.rerun()
    else:
        selected_label = st.selectbox(
            "Select Saved Analysis",
            labels,
            index=default_idx,
            key=f"{key_prefix}_history_select",
        )
        selected_id = option_map[selected_label]

    st.session_state["active_analysis_id"] = selected_id
    return get_analysis_bundle(selected_id)


def load_active_or_latest_analysis() -> tuple[dict[str, Any], Any] | None:
    """Return the currently selected analysis bundle or most recent persisted run."""
    init_db()
    active_id = st.session_state.get("active_analysis_id")
    if active_id is not None:
        bundle = get_analysis_bundle(int(active_id))
        if bundle is not None:
            return bundle

    history = list_analysis_history(limit=1)
    if history:
        latest_id = int(history[0]["analysis_id"])
        st.session_state["active_analysis_id"] = latest_id
        return get_analysis_bundle(latest_id)
    return None


def navigate_to(page_key: str) -> None:
    """Switch cleanly to a registered st.navigation Page object."""
    nav_pages = st.session_state.get("_nav_pages", {})
    target = nav_pages.get(page_key)
    if target is not None:
        st.switch_page(target)
