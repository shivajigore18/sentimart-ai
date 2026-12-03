"""Tests for NLP preprocessing: deduplication, HTML stripping, negations, emojis."""

from __future__ import annotations

from services.base_adapter import RawReview
from utils.preprocessing import (
    clean_for_model,
    normalize_for_keywords,
    preprocess_reviews,
    top_keywords,
)


def test_clean_for_model_strips_html_and_urls_but_keeps_emojis_and_negations() -> None:
    raw = "<p>Audio is <b>not good</b> at all! See https://example.com/item 😞</p>"
    cleaned = clean_for_model(raw)
    assert "<p>" not in cleaned
    assert "https://example.com" not in cleaned
    assert "not good" in cleaned
    assert "😞" in cleaned


def test_normalize_for_keywords_preserves_negations_and_emojis() -> None:
    _, tokens, keywords = normalize_for_keywords("Don't buy this, quality is not good! 😡")
    assert "not" in tokens
    assert "angry" in tokens
    assert "not_buy" in keywords or "not_good" in keywords


def test_preprocess_reviews_deduplicates_and_handles_missing_fields() -> None:
    reviews = [
        RawReview(
            review_id="1",
            review_title="Great sound",
            review_description="Battery lasts long.",
            rating=5.0,
            product_name="Headphones",
            platform_name="Amazon India",
        ),
        RawReview(
            review_id="2",
            review_title="Great sound",
            review_description="Battery lasts long!!!",
            rating=5.0,
            product_name="Headphones",
            platform_name="Amazon India",
        ),
        RawReview(
            review_id="3",
            review_title="",
            review_description="   ",
            rating=None,
            product_name="Headphones",
            platform_name="Amazon India",
        ),
    ]

    processed, duplicates_removed = preprocess_reviews(reviews)
    assert len(processed) == 1
    assert duplicates_removed == 1
    assert processed[0].model_text == "Great sound. Battery lasts long."


def test_top_keywords_counts_meaningful_terms() -> None:
    counts = dict(top_keywords([["battery", "great", "battery"], ["sound", "battery"]], limit=5))
    assert counts["battery"] == 3
