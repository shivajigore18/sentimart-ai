"""Review Explorer page for deep-dive search, inspection, and probability breakdown."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.analysis import filter_reviews_df
from utils.ui_helpers import (
    SENTIMENT_COLORS,
    load_active_or_latest_analysis,
    render_source_banner,
)


def render() -> None:
    """Render the interactive Review Explorer page."""
    st.title("Review Explorer")
    bundle = load_active_or_latest_analysis()
    if bundle is None:
        st.info("No analyzed dataset loaded yet. Analyze a product first.")
        return

    summary, df = bundle
    render_source_banner(summary)

    c1, c2, c3 = st.columns([2, 1.2, 1.2])
    search_q = c1.text_input(
        "Search reviews by keyword",
        placeholder="e.g. battery, mic, fabric, delivery, nahi...",
        key="exp_search",
    )
    sent_pick = c2.multiselect(
        "Sentiment",
        ["Positive", "Negative", "Neutral"],
        default=["Positive", "Negative", "Neutral"],
        key="exp_sent",
    )
    sort_by = c3.selectbox(
        "Sort By",
        ["Confidence (High -> Low)", "Rating (High -> Low)", "Rating (Low -> High)"],
        key="exp_sort",
    )

    filtered = filter_reviews_df(df, sentiments=sent_pick, search_query=search_q)
    if sort_by == "Confidence (High -> Low)":
        filtered = filtered.sort_values("confidence_score", ascending=False)
    elif sort_by == "Rating (High -> Low)":
        filtered = filtered.sort_values("rating", ascending=False, na_position="last")
    else:
        filtered = filtered.sort_values("rating", ascending=True, na_position="last")

    st.caption(f"Showing **{len(filtered)}** of **{len(df)}** reviews")

    for _, row in filtered.iterrows():
        label = str(row["sentiment_label"])
        color = SENTIMENT_COLORS.get(label, "#64748B")
        rating_txt = f"{row['rating']:.1f}★" if not pd.isna(row["rating"]) else "Unrated"
        title_txt = row["review_title"] or "(No Title)"
        date_txt = row["review_date"] or "No Date"

        with st.container(border=True):
            top_l, top_r = st.columns([4, 1.5])
            top_l.markdown(f"**{title_txt}** · `{row['review_id']}`")
            top_r.markdown(
                f"<div style='text-align:right;'>"
                f"<span style='background:{color}22; color:{color}; padding:3px 10px; border-radius:999px; font-weight:700; font-size:0.82rem;'>"
                f"{label} ({row['confidence_score']*100:.1f}%)</span></div>",
                unsafe_allow_html=True,
            )
            st.write(row["review_description"] or row["cleaned_text"])
            st.caption(
                f"Customer Rating: **{rating_txt}** &nbsp;|&nbsp; Date: {date_txt} &nbsp;|&nbsp; "
                f"P(Pos)={row['prob_positive']:.2f} · P(Neu)={row['prob_neutral']:.2f} · P(Neg)={row['prob_negative']:.2f}"
            )
