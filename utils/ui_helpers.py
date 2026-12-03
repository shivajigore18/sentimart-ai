"""Shared Streamlit UI helpers, Black & Red SaaS CSS theming, cached model loader, and KPIs."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from database.db import delete_analysis, get_analysis_bundle, init_db, list_analysis_history
from models.sentiment_model import SentimentAnalyzer, get_sentiment_analyzer

# Distinct, accessible chart colors on dark #1C1C1C surfaces
SENTIMENT_COLORS: dict[str, str] = {
    "Positive": "#10B981",
    "Neutral": "#F59E0B",
    "Negative": "#EF4444",
}

ACCENT_RED = "#E50914"
ACCENT_DARK_RED = "#B20710"
BG_MAIN = "#0B0B0B"
BG_SIDEBAR = "#151515"
BG_CARD = "#1C1C1C"
BORDER_SUBTLE = "#2B2B2B"
TEXT_PRIMARY = "#FFFFFF"
TEXT_SECONDARY = "#B3B3B3"

SOURCE_LABELS: dict[str, str] = {
    "authorized_api": "Authorized API / Provider",
    "public_json_ld": "Public Structured Metadata",
    "public_metadata_only": "Public Metadata Only",
    "csv_upload": "Uploaded CSV File",
    "manual_paste": "Manual Review Paste",
    "sample_dataset": "Demo Sample Dataset (Testing Only)",
}


@st.cache_resource(show_spinner="Loading pretrained multilingual sentiment model...")
def get_cached_analyzer() -> SentimentAnalyzer:
    """Load and cache the Hugging Face sentiment model once per server process."""
    analyzer = get_sentiment_analyzer()
    analyzer.load()
    return analyzer


def get_theme_mode() -> str:
    """Return active UI theme mode (fixed Dark Black & Red SaaS theme)."""
    st.session_state["theme_mode"] = "Dark"
    return "Dark"


def get_plotly_template() -> str:
    """Return matching Plotly template for the dark #1C1C1C theme."""
    return "plotly_dark"


def style_plotly_figure(fig: Any) -> Any:
    """Apply consistent Black & Red SaaS dark-card styling to a Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        font=dict(color=TEXT_PRIMARY),
        title_font=dict(color=TEXT_PRIMARY, size=16),
        legend=dict(font=dict(color=TEXT_SECONDARY)),
        xaxis=dict(gridcolor="#2A2A2A", zerolinecolor="#2A2A2A"),
        yaxis=dict(gridcolor="#2A2A2A", zerolinecolor="#2A2A2A"),
    )
    return fig


def inject_custom_css() -> None:
    """Inject consistent Black & Red (#0B0B0B / #E50914) SaaS CSS across all pages."""
    st.session_state["theme_mode"] = "Dark"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG_MAIN};
            color: {TEXT_PRIMARY};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {BG_SIDEBAR};
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        section[data-testid="stSidebar"] * {{
            color: {TEXT_PRIMARY};
        }}
        .block-container {{
            padding-top: 1.65rem;
            padding-bottom: 2.5rem;
        }}
        /* Primary buttons & form submit buttons */
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button,
        button[kind="primary"] {{
            background-color: {ACCENT_RED} !important;
            color: {TEXT_PRIMARY} !important;
            border: 1px solid {ACCENT_RED} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button:hover,
        button[kind="primary"]:hover {{
            background-color: {ACCENT_DARK_RED} !important;
            border-color: {ACCENT_DARK_RED} !important;
            color: {TEXT_PRIMARY} !important;
        }}
        /* Secondary & download buttons */
        .stButton > button[kind="secondary"],
        .stDownloadButton > button {{
            background-color: {BG_CARD} !important;
            color: {TEXT_PRIMARY} !important;
            border: 1px solid #3A3A3A !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {{
            border-color: {ACCENT_RED} !important;
            color: {TEXT_PRIMARY} !important;
        }}
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.4rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {BG_SIDEBAR};
            color: {TEXT_SECONDARY};
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 1rem;
            border: 1px solid transparent;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {BG_CARD} !important;
            color: {TEXT_PRIMARY} !important;
            border-bottom: 2px solid {ACCENT_RED} !important;
            font-weight: 700 !important;
        }}
        /* Inputs & selects */
        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input,
        .stDateInput input,
        div[data-baseweb="select"] > div {{
            background-color: {BG_SIDEBAR} !important;
            color: {TEXT_PRIMARY} !important;
            border: 1px solid #333333 !important;
            border-radius: 8px !important;
        }}
        .stTextInput input:focus,
        .stTextArea textarea:focus {{
            border-color: {ACCENT_RED} !important;
            box-shadow: 0 0 0 1px {ACCENT_RED} !important;
        }}
        [data-testid="stFileUploader"] section {{
            background-color: {BG_SIDEBAR} !important;
            border: 1px dashed #444444 !important;
            border-radius: 10px !important;
        }}
        /* Cards & Hero */
        .saas-hero {{
            background: linear-gradient(135deg, #151515 0%, #2B0609 55%, #8A060D 100%);
            border: 1px solid rgba(229, 9, 20, 0.45);
            padding: 1.85rem 2rem;
            border-radius: 16px;
            color: {TEXT_PRIMARY};
            margin-bottom: 1.5rem;
            box-shadow: 0 12px 32px rgba(229, 9, 20, 0.16);
        }}
        .saas-hero h1 {{
            margin: 0 0 0.5rem 0;
            font-size: clamp(1.4rem, 2.5vw, 1.95rem);
            font-weight: 700;
            color: {TEXT_PRIMARY};
        }}
        .saas-hero p {{
            margin: 0;
            font-size: clamp(0.92rem, 1.3vw, 1.02rem);
            color: #E5E5E5;
            line-height: 1.55;
        }}
        .kpi-card {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-top: 2px solid {ACCENT_RED};
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
            height: 100%;
            margin-bottom: 0.5rem;
        }}
        .kpi-label {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {TEXT_SECONDARY};
            font-weight: 600;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: clamp(1.25rem, 2vw, 1.65rem);
            font-weight: 700;
            color: {TEXT_PRIMARY};
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {TEXT_SECONDARY};
            margin-top: 0.25rem;
        }}
        .source-pill {{
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: rgba(229, 9, 20, 0.16);
            color: #FF6B73;
            border: 1px solid rgba(229, 9, 20, 0.45);
            margin-right: 0.45rem;
            margin-top: 0.25rem;
        }}
        .section-card {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }}
        .confirm-card {{
            background-color: {BG_CARD};
            border: 1px solid #383838;
            border-left: 4px solid {ACCENT_RED};
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
        }}
        .muted-text {{
            color: {TEXT_SECONDARY};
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
                    <div style="font-size:1.22rem; font-weight:700; color:{TEXT_PRIMARY};">{product_name}</div>
                    <div style="font-size:0.88rem; color:{TEXT_SECONDARY}; margin-top:0.15rem;">
                        Platform: <b style="color:{TEXT_PRIMARY};">{platform_name}</b> &nbsp;|&nbsp;
                        Analyzed: {created_at} &nbsp;|&nbsp;
                        Duplicates Removed: <b style="color:{TEXT_PRIMARY};">{dups}</b>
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
