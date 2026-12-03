"""SQLite database initialization and CRUD repository functions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, desc, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import DATA_DIR, settings
from database.models import AnalysisHistory, Base, Product, Review, SentimentResult

_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine, ensuring the SQLite directory exists."""
    url = database_url or settings.database_url
    if url.startswith("sqlite:///"):
        db_file = url.removeprefix("sqlite:///")
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


def init_db(database_url: str | None = None) -> sessionmaker[Session]:
    """Initialize database tables and return a bound sessionmaker."""
    global _ENGINE, _SESSION_FACTORY
    if database_url is not None:
        engine = create_db_engine(database_url)
        Base.metadata.create_all(engine)
        return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    if _SESSION_FACTORY is not None:
        return _SESSION_FACTORY

    if _ENGINE is None:
        _ENGINE = create_db_engine()
    Base.metadata.create_all(_ENGINE)
    _SESSION_FACTORY = sessionmaker(
        bind=_ENGINE, autoflush=False, expire_on_commit=False
    )
    return _SESSION_FACTORY


def save_analysis_result(
    summary: dict[str, Any],
    reviews_df: pd.DataFrame,
    session_factory: sessionmaker[Session] | None = None,
) -> int:
    """Persist product, analysis summary, reviews, and sentiment results atomically."""
    factory = session_factory or init_db()
    with factory() as session:
        product = session.scalar(
            select(Product).where(
                Product.name == summary["product_name"],
                Product.platform == summary["platform_name"],
                Product.product_url == summary.get("product_url", ""),
            )
        )
        if product is None:
            product = Product(
                name=summary["product_name"],
                platform=summary["platform_name"],
                product_url=summary.get("product_url", ""),
                external_id=summary.get("external_id"),
            )
            session.add(product)
            session.flush()

        analysis = AnalysisHistory(
            product_id=product.id,
            source_type=summary["source_type"],
            source_detail=summary.get("source_detail", ""),
            model_name=summary["model_name"],
            used_fallback=bool(summary.get("used_fallback", False)),
            raw_review_count=int(summary["raw_review_count"]),
            total_reviews=int(summary["total_reviews"]),
            duplicates_removed=int(summary["duplicates_removed"]),
            positive_count=int(summary["positive_count"]),
            negative_count=int(summary["negative_count"]),
            neutral_count=int(summary["neutral_count"]),
            positive_pct=float(summary["positive_pct"]),
            negative_pct=float(summary["negative_pct"]),
            neutral_pct=float(summary["neutral_pct"]),
            overall_sentiment_score=float(summary["overall_sentiment_score"]),
            average_rating=summary.get("average_rating"),
            status="completed",
        )
        session.add(analysis)
        session.flush()

        for _, row in reviews_df.iterrows():
            kw_list = row.get("keywords")
            if not isinstance(kw_list, list):
                kw_list = []

            review = Review(
                analysis_id=analysis.id,
                external_review_id=None
                if pd.isna(row.get("review_id"))
                else str(row.get("review_id")),
                review_title=str(row.get("review_title") or ""),
                review_description=str(row.get("review_description") or ""),
                cleaned_text=str(row.get("cleaned_text") or ""),
                keywords_json=json.dumps(kw_list),
                rating=None if pd.isna(row.get("rating")) else float(row["rating"]),
                review_date=None
                if pd.isna(row.get("review_date")) or not row.get("review_date")
                else str(row["review_date"]),
            )
            session.add(review)
            session.flush()

            sent = SentimentResult(
                review_id=review.id,
                sentiment_label=str(row["sentiment_label"]),
                confidence_score=float(row["confidence_score"]),
                prob_positive=float(row["prob_positive"]),
                prob_neutral=float(row["prob_neutral"]),
                prob_negative=float(row["prob_negative"]),
                model_name=summary["model_name"],
            )
            session.add(sent)

        session.commit()
        return int(analysis.id)


def list_analysis_history(
    limit: int = 50,
    session_factory: sessionmaker[Session] | None = None,
) -> list[dict[str, Any]]:
    """Return recent analysis history records joined with product metadata."""
    factory = session_factory or init_db()
    with factory() as session:
        stmt = (
            select(AnalysisHistory, Product)
            .join(Product, AnalysisHistory.product_id == Product.id)
            .order_by(desc(AnalysisHistory.created_at), desc(AnalysisHistory.id))
            .limit(limit)
        )
        rows = session.execute(stmt).all()
        results: list[dict[str, Any]] = []
        for analysis, product in rows:
            results.append(
                {
                    "analysis_id": analysis.id,
                    "product_id": product.id,
                    "product_name": product.name,
                    "platform_name": product.platform,
                    "product_url": product.product_url,
                    "external_id": product.external_id,
                    "source_type": analysis.source_type,
                    "source_detail": analysis.source_detail,
                    "model_name": analysis.model_name,
                    "used_fallback": analysis.used_fallback,
                    "raw_review_count": analysis.raw_review_count,
                    "total_reviews": analysis.total_reviews,
                    "duplicates_removed": analysis.duplicates_removed,
                    "positive_count": analysis.positive_count,
                    "negative_count": analysis.negative_count,
                    "neutral_count": analysis.neutral_count,
                    "positive_pct": analysis.positive_pct,
                    "negative_pct": analysis.negative_pct,
                    "neutral_pct": analysis.neutral_pct,
                    "overall_sentiment_score": analysis.overall_sentiment_score,
                    "average_rating": analysis.average_rating,
                    "created_at": analysis.created_at.strftime("%Y-%m-%d %H:%M UTC"),
                }
            )
        return results


def get_analysis_bundle(
    analysis_id: int,
    session_factory: sessionmaker[Session] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame] | None:
    """Load an analysis summary and its review-level DataFrame from SQLite."""
    factory = session_factory or init_db()
    with factory() as session:
        analysis = session.get(AnalysisHistory, analysis_id)
        if analysis is None:
            return None
        product = session.get(Product, analysis.product_id)
        if product is None:
            return None

        stmt = (
            select(Review, SentimentResult)
            .join(SentimentResult, SentimentResult.review_id == Review.id)
            .where(Review.analysis_id == analysis_id)
            .order_by(Review.id)
        )
        rows = session.execute(stmt).all()

        records: list[dict[str, Any]] = []
        for rev, sent in rows:
            try:
                kws = json.loads(rev.keywords_json or "[]")
            except ValueError:
                kws = []
            records.append(
                {
                    "review_id": rev.external_review_id or f"REV-{rev.id}",
                    "review_title": rev.review_title,
                    "review_description": rev.review_description,
                    "cleaned_text": rev.cleaned_text,
                    "rating": rev.rating,
                    "review_date": rev.review_date,
                    "product_name": product.name,
                    "platform_name": product.platform,
                    "sentiment_label": sent.sentiment_label,
                    "confidence_score": sent.confidence_score,
                    "prob_positive": sent.prob_positive,
                    "prob_neutral": sent.prob_neutral,
                    "prob_negative": sent.prob_negative,
                    "keywords": kws,
                }
            )

        summary = {
            "analysis_id": analysis.id,
            "product_id": product.id,
            "product_name": product.name,
            "platform_name": product.platform,
            "product_url": product.product_url,
            "external_id": product.external_id,
            "source_type": analysis.source_type,
            "source_detail": analysis.source_detail,
            "model_name": analysis.model_name,
            "used_fallback": analysis.used_fallback,
            "raw_review_count": analysis.raw_review_count,
            "total_reviews": analysis.total_reviews,
            "duplicates_removed": analysis.duplicates_removed,
            "positive_count": analysis.positive_count,
            "negative_count": analysis.negative_count,
            "neutral_count": analysis.neutral_count,
            "positive_pct": analysis.positive_pct,
            "negative_pct": analysis.negative_pct,
            "neutral_pct": analysis.neutral_pct,
            "overall_sentiment_score": analysis.overall_sentiment_score,
            "average_rating": analysis.average_rating,
            "created_at": analysis.created_at.strftime("%Y-%m-%d %H:%M UTC"),
        }
        return summary, pd.DataFrame(records)


def delete_analysis(
    analysis_id: int,
    session_factory: sessionmaker[Session] | None = None,
) -> bool:
    """Delete an analysis history entry and its cascaded reviews."""
    factory = session_factory or init_db()
    with factory() as session:
        analysis = session.get(AnalysisHistory, analysis_id)
        if analysis is None:
            return False
        session.delete(analysis)
        session.commit()
        return True
