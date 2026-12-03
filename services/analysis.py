"""End-to-end sentiment analysis orchestration, metrics, filtering, and comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from config.settings import settings
from database.db import save_analysis_result
from models.sentiment_model import SentimentAnalyzer, get_sentiment_analyzer
from services.base_adapter import RawReview
from utils.preprocessing import preprocess_reviews, top_keywords


@dataclass
class AnalysisOutput:
    """Container holding persisted analysis ID, summary KPIs, and review DataFrame."""

    analysis_id: int | None
    summary: dict[str, Any]
    df: pd.DataFrame
    positive_keywords: list[tuple[str, int]]
    negative_keywords: list[tuple[str, int]]


def compute_overall_sentiment_score(df: pd.DataFrame) -> float:
    """
    Compute the Overall Sentiment Score on a 0-100 scale.

    For each review i:
        net_polarity_i = P(Positive)_i - P(Negative)_i  in [-1, +1]
        score_i        = ((net_polarity_i + 1) / 2) * 100  in [0, 100]
    Overall Score = mean(score_i) across all analyzed reviews.
    """
    if df.empty:
        return 50.0
    net = df["prob_positive"].astype(float) - df["prob_negative"].astype(float)
    normalized = ((net + 1.0) / 2.0) * 100.0
    return round(float(normalized.mean()), 2)


def extract_sentiment_keywords(
    df: pd.DataFrame, limit: int = 15
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Return top positive and negative keywords from a review DataFrame."""
    if df.empty or "keywords" not in df.columns:
        return [], []
    pos_lists = df.loc[df["sentiment_label"] == "Positive", "keywords"].tolist()
    neg_lists = df.loc[df["sentiment_label"] == "Negative", "keywords"].tolist()
    return top_keywords(pos_lists, limit=limit), top_keywords(neg_lists, limit=limit)


def run_sentiment_pipeline(
    raw_reviews: list[RawReview],
    product_name: str,
    platform_name: str,
    product_url: str = "",
    external_id: str | None = None,
    source_type: str = "csv_upload",
    source_detail: str = "User Uploaded CSV",
    analyzer: SentimentAnalyzer | None = None,
    persist: bool = True,
    session_factory: sessionmaker[Session] | None = None,
) -> AnalysisOutput:
    """
    Preprocess reviews, classify sentiment, compute aggregate KPIs, and save to SQLite.
    """
    if not raw_reviews:
        raise ValueError("No reviews supplied for analysis.")

    capped_reviews = raw_reviews[: settings.max_reviews_per_run]
    processed, duplicates_removed = preprocess_reviews(capped_reviews)
    if not processed:
        raise ValueError("No valid review text remained after preprocessing.")

    engine = analyzer or get_sentiment_analyzer()
    predictions = engine.predict_batch([rev.model_text for rev in processed])

    records: list[dict[str, Any]] = []
    for idx, (rev, pred) in enumerate(zip(processed, predictions), start=1):
        records.append(
            {
                "review_id": rev.review_id or f"REV-{idx}",
                "review_title": rev.review_title,
                "review_description": rev.review_description,
                "cleaned_text": rev.model_text,
                "rating": rev.rating,
                "review_date": rev.review_date,
                "product_name": product_name or rev.product_name,
                "platform_name": platform_name or rev.platform_name,
                "sentiment_label": pred.label,
                "confidence_score": pred.confidence,
                "prob_positive": pred.prob_positive,
                "prob_neutral": pred.prob_neutral,
                "prob_negative": pred.prob_negative,
                "keywords": rev.keywords,
            }
        )

    df = pd.DataFrame(records)
    total = len(df)
    pos_count = int((df["sentiment_label"] == "Positive").sum())
    neg_count = int((df["sentiment_label"] == "Negative").sum())
    neu_count = int((df["sentiment_label"] == "Neutral").sum())

    valid_ratings = df["rating"].dropna()
    avg_rating = (
        round(float(valid_ratings.mean()), 2) if not valid_ratings.empty else None
    )

    overall_score = compute_overall_sentiment_score(df)
    summary: dict[str, Any] = {
        "product_name": (product_name or processed[0].product_name).strip(),
        "platform_name": (platform_name or processed[0].platform_name).strip(),
        "product_url": product_url.strip(),
        "external_id": external_id,
        "source_type": source_type,
        "source_detail": source_detail,
        "model_name": engine.active_model_name,
        "used_fallback": engine.is_fallback,
        "raw_review_count": len(capped_reviews),
        "total_reviews": total,
        "duplicates_removed": duplicates_removed,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "neutral_count": neu_count,
        "positive_pct": round((pos_count / total) * 100, 1),
        "negative_pct": round((neg_count / total) * 100, 1),
        "neutral_pct": round((neu_count / total) * 100, 1),
        "overall_sentiment_score": overall_score,
        "average_rating": avg_rating,
    }

    analysis_id: int | None = None
    if persist:
        analysis_id = save_analysis_result(
            summary=summary, reviews_df=df, session_factory=session_factory
        )
        summary["analysis_id"] = analysis_id

    pos_kw, neg_kw = extract_sentiment_keywords(df)
    return AnalysisOutput(
        analysis_id=analysis_id,
        summary=summary,
        df=df,
        positive_keywords=pos_kw,
        negative_keywords=neg_kw,
    )


def filter_reviews_df(
    df: pd.DataFrame,
    sentiments: list[str] | None = None,
    ratings: list[int] | None = None,
    date_range: tuple[str, str] | None = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Filter review DataFrame by sentiment, star rating, date range, and text search."""
    if df.empty:
        return df

    filtered = df.copy()
    if sentiments is not None:
        if len(sentiments) == 0:
            return filtered.iloc[0:0]
        filtered = filtered[filtered["sentiment_label"].isin(sentiments)]

    if ratings is not None:
        if len(ratings) == 0:
            return filtered.iloc[0:0]
        rating_mask = filtered["rating"].dropna().round().astype(int).isin(ratings)
        filtered = filtered.loc[rating_mask.reindex(filtered.index, fill_value=False)]

    if date_range and len(date_range) == 2 and "review_date" in filtered.columns:
        start_d, end_d = date_range
        parsed_dates = pd.to_datetime(filtered["review_date"], errors="coerce")
        in_range = (parsed_dates >= pd.to_datetime(start_d)) & (
            parsed_dates <= pd.to_datetime(end_d)
        )
        filtered = filtered.loc[in_range.fillna(False)]

    if search_query.strip():
        q = search_query.strip().lower()
        text_match = (
            filtered["review_title"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["review_description"]
            .fillna("")
            .str.lower()
            .str.contains(q, regex=False)
        )
        if "cleaned_text" in filtered.columns:
            text_match = text_match | filtered["cleaned_text"].fillna("").str.lower().str.contains(
                q, regex=False
            )
        if "review_id" in filtered.columns:
            text_match = text_match | filtered["review_id"].astype(str).str.lower().str.contains(
                q, regex=False
            )
        filtered = filtered[text_match]

    return filtered


def build_comparison_table(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a side-by-side comparison DataFrame from multiple analysis summaries."""
    if not summaries:
        return pd.DataFrame()

    rows = []
    for item in summaries:
        rows.append(
            {
                "Analysis ID": item.get("analysis_id"),
                "Product": item.get("product_name", "Unknown"),
                "Platform": item.get("platform_name", "Unknown"),
                "Data Source": item.get("source_detail") or item.get("source_type", ""),
                "Total Reviews": int(item.get("total_reviews", 0)),
                "Positive %": float(item.get("positive_pct", 0.0)),
                "Negative %": float(item.get("negative_pct", 0.0)),
                "Neutral %": float(item.get("neutral_pct", 0.0)),
                "Average Rating": item.get("average_rating"),
                "Sentiment Score (0-100)": float(item.get("overall_sentiment_score", 0.0)),
            }
        )
    return pd.DataFrame(rows)
