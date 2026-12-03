"""Advanced Sentiment Analytics Dashboard page."""

from __future__ import annotations

import logging
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

from database.db import delete_analysis, get_analysis_bundle, list_analysis_history
from services.analysis import extract_sentiment_keywords, filter_reviews_df
from services.base_adapter import RetrievalStatus
from utils.ui_helpers import (
    SENTIMENT_COLORS,
    get_plotly_template,
    get_theme_mode,
    load_active_or_latest_analysis,
    navigate_to,
    render_kpi_cards,
    render_source_banner,
)

logger = logging.getLogger(__name__)

SAFE_WORDCLOUD_COLORMAPS: dict[str, str] = {
    "dark": "viridis",
    "light": "plasma",
}
FALLBACK_COLORMAP = "viridis"


def _resolve_safe_colormap(is_dark: bool) -> str:
    """Return a Matplotlib-verified colormap name for Light or Dark theme."""
    preferred = SAFE_WORDCLOUD_COLORMAPS["dark" if is_dark else "light"]
    try:
        if preferred in matplotlib.colormaps:
            return preferred
        if "inferno" in matplotlib.colormaps:
            return "inferno"
    except Exception:
        pass
    return FALLBACK_COLORMAP


def generate_wordcloud_array(
    df: pd.DataFrame, is_dark: bool = False
) -> tuple[np.ndarray | None, str | None]:
    """
    Generate a WordCloud RGB numpy array safely.

    Returns (image_array, info_or_error_message). Never raises on empty input,
    insufficient frequencies, or Matplotlib/WordCloud rendering errors.
    """
    if df is None or df.empty:
        return None, "No reviews available to generate a word cloud."

    all_words: list[str] = []
    if "keywords" in df.columns:
        for kw_list in df["keywords"]:
            if isinstance(kw_list, list):
                all_words.extend(str(w).strip() for w in kw_list if str(w).strip())

    if not all_words and "cleaned_text" in df.columns:
        raw_texts = df["cleaned_text"].dropna().astype(str).tolist()
        all_words = [tok.strip() for txt in raw_texts for tok in txt.split() if tok.strip()]

    if not all_words and "review_description" in df.columns:
        raw_texts = df["review_description"].dropna().astype(str).tolist()
        all_words = [tok.strip() for txt in raw_texts for tok in txt.split() if tok.strip()]

    cleaned_words = [w.replace("_", " ").strip() for w in all_words if len(w.strip()) > 1]
    if not cleaned_words:
        return None, "Not enough meaningful words to generate a word cloud."

    text_blob = " ".join(cleaned_words)
    colormap = _resolve_safe_colormap(is_dark)
    background = "#162033" if is_dark else "#FFFFFF"

    try:
        wc = WordCloud(
            width=900,
            height=420,
            background_color=background,
            colormap=colormap,
            max_words=90,
            collocations=False,
        ).generate(text_blob)
        return wc.to_array(), None
    except ValueError as exc:
        logger.warning("WordCloud generation skipped (%s): %s", colormap, exc)
        return None, "Not enough word variety to render a word cloud for this selection."
    except Exception as exc:
        logger.exception("Unexpected WordCloud failure: %s", exc)
        return None, "Word cloud visualization is temporarily unavailable."


def _render_wordcloud(df: pd.DataFrame, is_dark: bool) -> None:
    """Display the WordCloud image or a clean fallback message."""
    img_array, msg = generate_wordcloud_array(df, is_dark=is_dark)
    if img_array is not None:
        st.image(img_array, use_container_width=True)
    else:
        st.info(msg or "Not enough text tokens to build a word cloud.")


def render() -> None:
    """Render the Sentiment Analytics Dashboard."""
    st.title("Sentiment Analytics Dashboard")

    last_res = st.session_state.get("last_adapter_result")
    if (
        last_res is not None
        and getattr(last_res, "status", None) is not None
        and last_res.status != RetrievalStatus.SUCCESS
    ):
        st.warning(
            f"**{last_res.platform} URL Status ({last_res.status.value.replace('_', ' ').title()})**: "
            f"{last_res.message}"
        )

    history = list_analysis_history(limit=50)
    if not history:
        st.info(
            "No product reviews have been analyzed yet. Go to **Analyze Product** to upload a CSV, "
            "paste reviews manually, or explore a labeled sample dataset."
        )
        if st.button("Go to Analyze Product", type="primary"):
            navigate_to("analyze")
        return

    option_map = {
        f"#{h['analysis_id']} · {h['product_name']} ({h['platform_name']} · {h['total_reviews']} reviews)": h[
            "analysis_id"
        ]
        for h in history
    }
    active_bundle = load_active_or_latest_analysis()
    default_id = active_bundle[0]["analysis_id"] if active_bundle else history[0]["analysis_id"]
    labels = list(option_map.keys())
    default_idx = next(
        (i for i, lbl in enumerate(labels) if option_map[lbl] == default_id), 0
    )

    col_sel, col_del = st.columns([4, 1])
    with col_sel:
        selected_label = st.selectbox(
            "Select Saved Analysis", labels, index=default_idx, key="dash_history_select"
        )
    selected_id = option_map[selected_label]
    st.session_state["active_analysis_id"] = selected_id

    with col_del:
        st.write("")
        st.write("")
        if st.button("Delete Run", use_container_width=True):
            delete_analysis(selected_id)
            st.session_state.pop("active_analysis_id", None)
            st.rerun()

    bundle = get_analysis_bundle(selected_id)
    if bundle is None:
        st.error("Could not load selected analysis from SQLite.")
        return

    summary, df = bundle
    render_source_banner(summary)
    render_kpi_cards(summary)

    st.markdown("---")
    st.subheader("Interactive Filters")
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.6, 1.4, 1.4, 1.2])

    with f_col1:
        selected_sentiments = st.multiselect(
            "Sentiment Class",
            ["Positive", "Negative", "Neutral"],
            default=["Positive", "Negative", "Neutral"],
            key="dash_sent_filter",
        )

    available_ratings = sorted(
        {int(round(r)) for r in df["rating"].dropna().tolist() if 1 <= round(r) <= 5}
    )
    with f_col2:
        selected_ratings = st.multiselect(
            "Star Rating",
            available_ratings,
            default=available_ratings,
            placeholder="All ratings" if not available_ratings else "Select stars",
            key="dash_rating_filter",
        )
    with f_col3:
        include_unrated = st.checkbox(
            "Include unrated reviews", value=True, key="dash_include_unrated"
        )

    parsed_dates = pd.to_datetime(df["review_date"], errors="coerce").dropna()
    date_range_val: tuple[str, str] | None = None
    with f_col4:
        if not parsed_dates.empty:
            min_d = parsed_dates.min().date()
            max_d = parsed_dates.max().date()
            picked = st.date_input(
                "Date Range",
                value=(min_d, max_d),
                min_value=min_d,
                max_value=max_d,
                key="dash_date_filter",
            )
            if isinstance(picked, tuple) and len(picked) == 2:
                date_range_val = (picked[0].strftime("%Y-%m-%d"), picked[1].strftime("%Y-%m-%d"))
        else:
            st.caption("No review dates in dataset")

    # Apply filters carefully while preserving unrated rows when requested
    filtered_df = filter_reviews_df(
        df,
        sentiments=selected_sentiments,
        ratings=None,
        date_range=date_range_val,
    )
    if available_ratings:
        has_rating = filtered_df["rating"].notna()
        matches_rating = (
            filtered_df["rating"].dropna().round().astype(int).isin(selected_ratings)
        )
        keep_mask = matches_rating.reindex(filtered_df.index, fill_value=False)
        if include_unrated:
            keep_mask = keep_mask | (~has_rating)
        filtered_df = filtered_df.loc[keep_mask]

    if filtered_df.empty:
        st.warning("No reviews match the active filters. Adjust filters above to inspect data.")
        return

    template = get_plotly_template()
    is_dark = get_theme_mode() == "Dark"

    # Row 1: Pie + Bar charts
    c_left, c_right = st.columns(2)
    counts_df = (
        filtered_df["sentiment_label"]
        .value_counts()
        .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
        .reset_index()
    )
    counts_df.columns = ["Sentiment", "Count"]

    with c_left:
        fig_pie = px.pie(
            counts_df,
            names="Sentiment",
            values="Count",
            hole=0.45,
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title="Sentiment Distribution",
            template=template,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    with c_right:
        conf_by_sent = (
            filtered_df.groupby("sentiment_label", as_index=False)["confidence_score"]
            .mean()
            .rename(columns={"sentiment_label": "Sentiment", "confidence_score": "Avg Confidence"})
        )
        bar_df = counts_df.merge(conf_by_sent, on="Sentiment", how="left").fillna(0.0)
        fig_bar = px.bar(
            bar_df,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text="Count",
            hover_data={"Avg Confidence": ":.2f"},
            title="Sentiment Volume Comparison",
            template=template,
        )
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # Row 2: Rating Distribution + Sentiment Trend Over Time
    c_rat, c_trend = st.columns(2)
    with c_rat:
        rated_df = filtered_df.dropna(subset=["rating"]).copy()
        if rated_df.empty:
            st.info("No numeric star ratings available for a rating distribution chart.")
        else:
            rated_df["Stars"] = rated_df["rating"].round().astype(int).astype(str) + "★"
            rating_counts = (
                rated_df.groupby(["Stars", "sentiment_label"], as_index=False)
                .size()
                .rename(columns={"size": "Reviews", "sentiment_label": "Sentiment"})
            )
            fig_rat = px.bar(
                rating_counts,
                x="Stars",
                y="Reviews",
                color="Sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                barmode="stack",
                category_orders={"Stars": ["1★", "2★", "3★", "4★", "5★"]},
                title="Star Rating Distribution vs. Predicted Sentiment",
                template=template,
            )
            st.plotly_chart(fig_rat, use_container_width=True)

    with c_trend:
        dated_df = filtered_df.copy()
        dated_df["parsed_date"] = pd.to_datetime(dated_df["review_date"], errors="coerce")
        dated_df = dated_df.dropna(subset=["parsed_date"])
        if dated_df.empty:
            st.info("Review dates are not present in this dataset to plot a time trend.")
        else:
            dated_df["Date"] = dated_df["parsed_date"].dt.to_period("W").apply(lambda p: p.start_time)
            dated_df["Polarity"] = (dated_df["prob_positive"] - dated_df["prob_negative"] + 1) * 50
            trend = (
                dated_df.groupby("Date", as_index=False)
                .agg(Sentiment_Score=("Polarity", "mean"), Reviews=("review_id", "count"))
                .sort_values("Date")
            )
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=trend["Date"],
                    y=trend["Sentiment_Score"],
                    mode="lines+markers",
                    name="Sentiment Score (0-100)",
                    line=dict(color="#4F46E5", width=3),
                )
            )
            fig_trend.update_layout(
                title="Sentiment Score Trend Over Time",
                yaxis_title="Score (0–100)",
                yaxis_range=[0, 100],
                template=template,
            )
            st.plotly_chart(fig_trend, use_container_width=True)

    # Row 3: Positive & Negative Keywords + Word Cloud
    pos_kw, neg_kw = extract_sentiment_keywords(filtered_df, limit=12)
    k_col1, k_col2 = st.columns(2)
    with k_col1:
        if pos_kw:
            kw_df = pd.DataFrame(pos_kw, columns=["Keyword", "Frequency"]).sort_values("Frequency")
            fig_pos = px.bar(
                kw_df,
                x="Frequency",
                y="Keyword",
                orientation="h",
                title="Most Frequent Positive Keywords",
                color_discrete_sequence=["#10B981"],
                template=template,
            )
            st.plotly_chart(fig_pos, use_container_width=True)
        else:
            st.info("No positive keywords found in the filtered subset.")

    with k_col2:
        if neg_kw:
            kw_df = pd.DataFrame(neg_kw, columns=["Keyword", "Frequency"]).sort_values("Frequency")
            fig_neg = px.bar(
                kw_df,
                x="Frequency",
                y="Keyword",
                orientation="h",
                title="Most Frequent Negative Keywords",
                color_discrete_sequence=["#EF4444"],
                template=template,
            )
            st.plotly_chart(fig_neg, use_container_width=True)
        else:
            st.info("No negative keywords found in the filtered subset.")

    st.subheader("Customer Voice Word Cloud")
    _render_wordcloud(filtered_df, is_dark=is_dark)

    # Review-level table
    st.subheader("Review-Level Sentiment Classifications")
    display_cols = [
        "review_id",
        "review_title",
        "review_description",
        "sentiment_label",
        "confidence_score",
        "rating",
        "review_date",
    ]
    st.dataframe(
        filtered_df[display_cols].rename(
            columns={
                "review_id": "Review ID",
                "review_title": "Title",
                "review_description": "Original Review",
                "sentiment_label": "Predicted Sentiment",
                "confidence_score": "Confidence",
                "rating": "Star Rating",
                "review_date": "Date",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Export section (wired in Phase 7 via utils/export.py)
    try:
        from utils.export import export_csv_bytes, export_excel_bytes, export_pdf_bytes

        st.divider()
        st.subheader("Download Analysis Reports")
        e1, e2, e3 = st.columns(3)
        safe_slug = summary["product_name"].lower().replace(" ", "_")[:32]
        with e1:
            st.download_button(
                "Download CSV Report",
                data=export_csv_bytes(summary, filtered_df),
                file_name=f"{safe_slug}_sentiment.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with e2:
            st.download_button(
                "Download Excel Report (.xlsx)",
                data=export_excel_bytes(summary, filtered_df),
                file_name=f"{safe_slug}_sentiment.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with e3:
            st.download_button(
                "Download PDF Report",
                data=export_pdf_bytes(summary, filtered_df, pos_kw, neg_kw),
                file_name=f"{safe_slug}_sentiment_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
    except ImportError:
        pass
