"""Tests for CSV, Excel, and PDF report exports and product comparison."""

from __future__ import annotations

import io

import pandas as pd

from services.analysis import build_comparison_table
from utils.export import export_csv_bytes, export_excel_bytes, export_pdf_bytes


def _sample_summary_and_df() -> tuple[dict, pd.DataFrame]:
    summary = {
        "analysis_id": 1,
        "product_name": "SoundCore Q20i",
        "platform_name": "Amazon India",
        "product_url": "https://www.amazon.in/dp/B09XS7JWHH",
        "source_type": "csv_upload",
        "source_detail": "Uploaded CSV File",
        "model_name": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        "created_at": "2026-12-03 14:00 UTC",
        "total_reviews": 2,
        "duplicates_removed": 0,
        "positive_count": 1,
        "negative_count": 1,
        "neutral_count": 0,
        "positive_pct": 50.0,
        "negative_pct": 50.0,
        "neutral_pct": 0.0,
        "average_rating": 3.0,
        "overall_sentiment_score": 52.5,
    }
    df = pd.DataFrame(
        [
            {
                "review_id": "R1",
                "product_name": "SoundCore Q20i",
                "platform_name": "Amazon India",
                "review_title": "Great ANC",
                "review_description": "Awesome sound and battery! 😊",
                "rating": 5.0,
                "review_date": "2026-10-01",
                "sentiment_label": "Positive",
                "confidence_score": 0.94,
                "prob_positive": 0.94,
                "prob_neutral": 0.04,
                "prob_negative": 0.02,
            },
            {
                "review_id": "R2",
                "product_name": "SoundCore Q20i",
                "platform_name": "Amazon India",
                "review_title": "Weak mic",
                "review_description": "Call clarity is poor 😞",
                "rating": 1.0,
                "review_date": "2026-10-03",
                "sentiment_label": "Negative",
                "confidence_score": 0.89,
                "prob_positive": 0.03,
                "prob_neutral": 0.08,
                "prob_negative": 0.89,
            },
        ]
    )
    return summary, df


def test_export_csv_excel_and_pdf_reports() -> None:
    summary, df = _sample_summary_and_df()

    csv_bytes = export_csv_bytes(summary, df)
    assert b"SoundCore Q20i" in csv_bytes
    assert b"Positive" in csv_bytes

    xlsx_bytes = export_excel_bytes(summary, df)
    sheets = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name=None)
    assert "Summary" in sheets and "Reviews" in sheets
    assert len(sheets["Reviews"]) == 2

    pdf_bytes = export_pdf_bytes(
        summary, df, positive_keywords=[("sound", 1)], negative_keywords=[("poor", 1)]
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500


def test_build_comparison_table() -> None:
    s1, _ = _sample_summary_and_df()
    s2 = dict(s1, analysis_id=2, product_name="Noise Watch", platform_name="Flipkart", overall_sentiment_score=72.0)
    comp = build_comparison_table([s1, s2])
    assert len(comp) == 2
    assert list(comp["Platform"]) == ["Amazon India", "Flipkart"]
