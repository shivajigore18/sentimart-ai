"""Tests for backend analysis calculations, filtering, comparison, and SQLite CRUD."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd

from database.db import (
    delete_analysis,
    get_analysis_bundle,
    init_db,
    list_analysis_history,
)
from models.sentiment_model import SentimentAnalyzer
from services.analysis import (
    build_comparison_table,
    compute_overall_sentiment_score,
    filter_reviews_df,
    run_sentiment_pipeline,
)
from services.base_adapter import RawReview


def _make_offline_analyzer() -> SentimentAnalyzer:
    analyzer = SentimentAnalyzer(allow_fallback=True)
    with patch.object(
        analyzer, "_load_transformer_weights", side_effect=OSError("test offline")
    ):
        analyzer.load()
    return analyzer


def test_overall_sentiment_score_formula() -> None:
    df = pd.DataFrame(
        [
            {"prob_positive": 1.0, "prob_neutral": 0.0, "prob_negative": 0.0},
            {"prob_positive": 0.0, "prob_neutral": 0.0, "prob_negative": 1.0},
        ]
    )
    assert compute_overall_sentiment_score(df) == 50.0

    all_pos = pd.DataFrame(
        [{"prob_positive": 0.9, "prob_neutral": 0.1, "prob_negative": 0.0}]
    )
    assert compute_overall_sentiment_score(all_pos) == 95.0


def test_pipeline_and_sqlite_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "test_sentiment.db"
    factory = init_db(f"sqlite:///{db_path.as_posix()}")
    analyzer = _make_offline_analyzer()

    raw_reviews = [
        RawReview(
            review_id="R1",
            review_title="Awesome battery",
            review_description="Great sound quality and fast delivery!",
            rating=5.0,
            review_date="2026-10-01",
            product_name="Earbuds X",
            platform_name="Amazon India",
        ),
        RawReview(
            review_id="R2",
            review_title="Awesome battery",
            review_description="Great sound quality and fast delivery!",
            rating=5.0,
            review_date="2026-10-01",
            product_name="Earbuds X",
            platform_name="Amazon India",
        ),
        RawReview(
            review_id="R3",
            review_title="Broken mic",
            review_description="Worst microphone, completely useless and slow support.",
            rating=1.0,
            review_date="2026-10-10",
            product_name="Earbuds X",
            platform_name="Amazon India",
        ),
    ]

    output = run_sentiment_pipeline(
        raw_reviews=raw_reviews,
        product_name="Earbuds X",
        platform_name="Amazon India",
        product_url="https://www.amazon.in/dp/B0TEST1234",
        external_id="B0TEST1234",
        source_type="csv_upload",
        source_detail="Test CSV",
        analyzer=analyzer,
        persist=True,
        session_factory=factory,
    )

    assert output.analysis_id is not None
    assert output.summary["raw_review_count"] == 3
    assert output.summary["duplicates_removed"] == 1
    assert output.summary["total_reviews"] == 2
    assert output.summary["average_rating"] == 3.0

    history = list_analysis_history(session_factory=factory)
    assert len(history) == 1
    assert history[0]["product_name"] == "Earbuds X"

    bundle = get_analysis_bundle(output.analysis_id, session_factory=factory)
    assert bundle is not None
    loaded_summary, loaded_df = bundle
    assert loaded_summary["total_reviews"] == 2
    assert len(loaded_df) == 2

    filtered = filter_reviews_df(
        loaded_df,
        sentiments=["Positive"],
        ratings=[5],
        date_range=("2026-09-30", "2026-10-05"),
        search_query="battery",
    )
    assert len(filtered) == 1

    # Empty sentiment or rating lists must return 0 rows, not bypass filters
    assert len(filter_reviews_df(loaded_df, sentiments=[])) == 0
    assert len(filter_reviews_df(loaded_df, ratings=[])) == 0
    assert len(filter_reviews_df(loaded_df, search_query="R3")) == 1

    comp = build_comparison_table([loaded_summary])
    assert len(comp) == 1
    assert comp.iloc[0]["Total Reviews"] == 2

    assert delete_analysis(output.analysis_id, session_factory=factory) is True
    assert list_analysis_history(session_factory=factory) == []
