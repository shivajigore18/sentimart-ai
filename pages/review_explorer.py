"""Review Explorer page for deep-dive search, inspection, and probability breakdown."""

from __future__ import annotations

import html
import math

import pandas as pd
import streamlit as st

from services.analysis import filter_reviews_df
from utils.ui_helpers import (
    SENTIMENT_COLORS,
    navigate_to,
    render_history_selector,
    render_source_banner,
)

PAGE_SIZE = 20


def render() -> None:
    """Render the interactive Review Explorer page."""
    st.title("Review Explorer")
    bundle = render_history_selector("exp", allow_delete=False)
    if bundle is None:
        st.info("No analyzed dataset loaded yet. Analyze a product first.")
        if st.button("Go to Analyze Product", type="primary", key="exp_go_analyze"):
            navigate_to("analyze")
        return

    summary, df = bundle
    render_source_banner(summary)

    c1, c2, c3, c4 = st.columns([2, 1.3, 1.2, 1.2])
    search_q = c1.text_input(
        "Search reviews by keyword or ID",
        placeholder="e.g. battery, mic, fabric, nahi, AMZ-101...",
        key="exp_search",
    )
    sent_pick = c2.multiselect(
        "Sentiment",
        ["Positive", "Negative", "Neutral"],
        default=["Positive", "Negative", "Neutral"],
        key="exp_sent",
    )

    available_ratings = sorted(
        {int(round(r)) for r in df["rating"].dropna().tolist() if 1 <= round(r) <= 5}
    )
    rating_pick = c3.multiselect(
        "Star Rating",
        available_ratings,
        default=available_ratings,
        placeholder="All ratings" if not available_ratings else "Select stars",
        key="exp_rating",
    )
    sort_by = c4.selectbox(
        "Sort By",
        ["Confidence (High -> Low)", "Rating (High -> Low)", "Rating (Low -> High)"],
        key="exp_sort",
    )
    include_unrated = st.checkbox(
        "Include unrated reviews", value=True, key="exp_include_unrated"
    )

    filtered = filter_reviews_df(df, sentiments=sent_pick, search_query=search_q)
    if available_ratings:
        has_rating = filtered["rating"].notna()
        matches_rating = (
            filtered["rating"].dropna().round().astype(int).isin(rating_pick)
        )
        keep_mask = matches_rating.reindex(filtered.index, fill_value=False)
        if include_unrated:
            keep_mask = keep_mask | (~has_rating)
        filtered = filtered.loc[keep_mask]

    if sort_by == "Confidence (High -> Low)":
        filtered = filtered.sort_values("confidence_score", ascending=False)
    elif sort_by == "Rating (High -> Low)":
        filtered = filtered.sort_values("rating", ascending=False, na_position="last")
    else:
        filtered = filtered.sort_values("rating", ascending=True, na_position="last")

    total_matches = len(filtered)
    st.caption(f"Showing **{total_matches}** of **{len(df)}** reviews")

    if total_matches == 0:
        st.warning("No reviews match the current search and filter criteria.")
        return

    total_pages = max(1, math.ceil(total_matches / PAGE_SIZE))
    page_num = 1
    if total_pages > 1:
        page_num = int(
            st.number_input(
                f"Page (1–{total_pages})",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key="exp_page",
            )
        )

    start = (page_num - 1) * PAGE_SIZE
    page_df = filtered.iloc[start : start + PAGE_SIZE]

    for _, row in page_df.iterrows():
        label = str(row["sentiment_label"])
        color = SENTIMENT_COLORS.get(label, "#64748B")
        rating_txt = f"{row['rating']:.1f}★" if not pd.isna(row["rating"]) else "Unrated"
        title_txt = row["review_title"] or "(No Title)"
        date_txt = row["review_date"] or "No Date"

        with st.container(border=True):
            top_l, top_r = st.columns([4, 1.5])
            top_l.markdown(f"**{title_txt}** · `{row['review_id']}`")
            safe_label = html.escape(label)
            top_r.markdown(
                f"<div style='text-align:right;'>"
                f"<span style='background:{color}22; color:{color}; padding:3px 10px; border-radius:999px; font-weight:700; font-size:0.82rem;'>"
                f"{safe_label} ({row['confidence_score']*100:.1f}%)</span></div>",
                unsafe_allow_html=True,
            )
            st.write(row["review_description"] or row["cleaned_text"])
            st.caption(
                f"Customer Rating: **{rating_txt}** &nbsp;|&nbsp; Date: {date_txt} &nbsp;|&nbsp; "
                f"P(Pos)={row['prob_positive']:.2f} · P(Neu)={row['prob_neutral']:.2f} · P(Neg)={row['prob_negative']:.2f}"
            )
