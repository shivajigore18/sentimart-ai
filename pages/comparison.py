"""Product Comparison page for side-by-side sentiment and rating benchmarking."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from database.db import list_analysis_history
from services.analysis import build_comparison_table, run_sentiment_pipeline
from services.review_processor import list_sample_products, load_sample_reviews
from utils.ui_helpers import (
    SENTIMENT_COLORS,
    get_cached_analyzer,
    get_plotly_template,
    style_plotly_figure,
)


def render() -> None:
    """Render the multi-product Sentiment Comparison page."""
    st.title("Product Comparison")
    st.caption(
        "Compare two or more analyzed products side by side across sentiment ratios, "
        "customer ratings, overall sentiment score, review counts, and data sources."
    )

    history = list_analysis_history(limit=50)
    valid_history = [h for h in history if int(h.get("total_reviews", 0)) > 0]

    if len(valid_history) < 2:
        st.info(
            "You need at least **2 analyzed products** with review data in history to run a comparison. "
            "Analyze products on **Analyze Product** or run a quick demo comparison below using the labeled sample datasets."
        )
        samples = list_sample_products()
        if len(samples) >= 2 and st.button(
            "Analyze Sample Products for Comparison", type="primary"
        ):
            analyzer = get_cached_analyzer()
            with st.spinner("Analyzing sample Amazon India, Flipkart, and Meesho products..."):
                for item in samples[:3]:
                    raw = load_sample_reviews(item["product_name"])
                    run_sentiment_pipeline(
                        raw_reviews=raw,
                        product_name=item["product_name"],
                        platform_name=item["platform_name"],
                        source_type="sample_dataset",
                        source_detail="Built-in Labeled Sample Dataset",
                        analyzer=analyzer,
                        persist=True,
                    )
            st.rerun()
        return

    option_map = {
        f"#{h['analysis_id']} · {h['product_name']} ({h['platform_name']} · {h['total_reviews']} reviews · {h['source_detail']})": h
        for h in valid_history
    }
    labels = list(option_map.keys())

    selected_labels = st.multiselect(
        "Select 2 or more analyzed products to compare",
        labels,
        default=labels[: min(3, len(labels))],
        key="compare_select",
    )

    if len(selected_labels) < 2:
        st.warning("Select at least 2 products above to display comparison analytics.")
        return

    selected_summaries = [option_map[lbl] for lbl in selected_labels]
    comp_df = build_comparison_table(selected_summaries)
    comp_df["Display Label"] = (
        "#" + comp_df["Analysis ID"].astype(str) + " · " + comp_df["Product"] + " (" + comp_df["Platform"] + ")"
    )

    # Highlight top product by Overall Sentiment Score
    best_row = comp_df.sort_values("Sentiment Score (0-100)", ascending=False).iloc[0]
    st.success(
        f"Highest Sentiment Score: **{best_row['Product']}** ({best_row['Platform']}) — "
        f"**{best_row['Sentiment Score (0-100)']:.1f} / 100** across **{best_row['Total Reviews']}** reviews "
        f"(Source: {best_row['Data Source']})."
    )

    st.subheader("Side-by-Side Comparison Table")
    table_view = comp_df.drop(columns=["Display Label"]).copy()
    table_view["Average Rating"] = table_view["Average Rating"].apply(
        lambda v: f"{float(v):.2f} / 5" if v is not None and str(v) != "nan" else "N/A"
    )
    st.dataframe(table_view, use_container_width=True, hide_index=True)

    template = get_plotly_template()
    c1, c2 = st.columns(2)

    with c1:
        melted = comp_df.melt(
            id_vars=["Display Label", "Product", "Platform"],
            value_vars=["Positive %", "Neutral %", "Negative %"],
            var_name="Sentiment",
            value_name="Percentage",
        )
        melted["Sentiment"] = melted["Sentiment"].str.replace(" %", "", regex=False)
        fig_pct = px.bar(
            melted,
            x="Display Label",
            y="Percentage",
            color="Sentiment",
            barmode="group",
            color_discrete_map=SENTIMENT_COLORS,
            title="Sentiment Breakdown Comparison (%)",
            template=template,
        )
        fig_pct.update_layout(xaxis_title="", yaxis_range=[0, 100])
        style_plotly_figure(fig_pct)
        st.plotly_chart(fig_pct, use_container_width=True)

    with c2:
        fig_score = px.bar(
            comp_df,
            x="Display Label",
            y="Sentiment Score (0-100)",
            color="Platform",
            text="Sentiment Score (0-100)",
            color_discrete_sequence=["#E50914", "#3B82F6", "#F59E0B", "#10B981"],
            title="Overall Sentiment Score (0–100)",
            template=template,
        )
        fig_score.update_layout(yaxis_range=[0, 100], xaxis_title="")
        style_plotly_figure(fig_score)
        st.plotly_chart(fig_score, use_container_width=True)

    rated_comp = comp_df.dropna(subset=["Average Rating"]).copy()
    if not rated_comp.empty:
        fig_rat = px.bar(
            rated_comp,
            x="Display Label",
            y="Average Rating",
            color="Platform",
            text="Average Rating",
            color_discrete_sequence=["#E50914", "#3B82F6", "#F59E0B", "#10B981"],
            title="Average Customer Star Rating Comparison (1–5★)",
            template=template,
        )
        fig_rat.update_layout(yaxis_range=[0, 5], xaxis_title="")
        style_plotly_figure(fig_rat)
        st.plotly_chart(fig_rat, use_container_width=True)

    st.download_button(
        "Download Comparison Table (CSV)",
        data=table_view.to_csv(index=False).encode("utf-8-sig"),
        file_name="product_sentiment_comparison.csv",
        mime="text/csv",
    )
