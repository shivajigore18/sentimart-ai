"""SQLAlchemy ORM models for Products, Reviews, Sentiment Results, and Analysis History."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all ORM entities."""


class Product(Base):
    """Represents an e-commerce product analyzed in the application."""

    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    platform: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    product_url: Mapped[str] = mapped_column(String(1024), default="", nullable=False)
    external_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    analyses: Mapped[list[AnalysisHistory]] = relationship(
        back_populates="product", cascade="all, delete-orphan"
    )


class AnalysisHistory(Base):
    """Stores summary metrics and provenance for each completed analysis run."""

    __tablename__ = "analysis_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source_detail: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    used_fallback: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    raw_review_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_reviews: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicates_removed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    positive_count: Mapped[int] = mapped_column(Integer, nullable=False)
    negative_count: Mapped[int] = mapped_column(Integer, nullable=False)
    neutral_count: Mapped[int] = mapped_column(Integer, nullable=False)

    positive_pct: Mapped[float] = mapped_column(Float, nullable=False)
    negative_pct: Mapped[float] = mapped_column(Float, nullable=False)
    neutral_pct: Mapped[float] = mapped_column(Float, nullable=False)

    overall_sentiment_score: Mapped[float] = mapped_column(Float, nullable=False)
    average_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )

    product: Mapped[Product] = relationship(back_populates="analyses")
    reviews: Mapped[list[Review]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )


class Review(Base):
    """Stores preprocessed review fields without personal user identifiers."""

    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(
        ForeignKey("analysis_history.id", ondelete="CASCADE"), nullable=False, index=True
    )
    external_review_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    review_title: Mapped[str] = mapped_column(Text, default="", nullable=False)
    review_description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    cleaned_text: Mapped[str] = mapped_column(Text, nullable=False)
    keywords_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    review_date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    analysis: Mapped[AnalysisHistory] = relationship(back_populates="reviews")
    sentiment_result: Mapped[SentimentResult | None] = relationship(
        back_populates="review", cascade="all, delete-orphan", uselist=False
    )


class SentimentResult(Base):
    """Stores model-predicted sentiment label and class probabilities per review."""

    __tablename__ = "sentiment_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    review_id: Mapped[int] = mapped_column(
        ForeignKey("reviews.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )
    sentiment_label: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    prob_positive: Mapped[float] = mapped_column(Float, nullable=False)
    prob_neutral: Mapped[float] = mapped_column(Float, nullable=False)
    prob_negative: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    review: Mapped[Review] = relationship(back_populates="sentiment_result")
