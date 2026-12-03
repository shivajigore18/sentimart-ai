"""Downloadable CSV, Excel (.xlsx), and PDF report generators."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
from fpdf import FPDF


def _pdf_safe_text(value: Any, max_len: int | None = None) -> str:
    """Convert arbitrary Unicode/emoji review text into Latin-1 safe text for built-in PDF fonts."""
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    text = text.replace("\r", " ").replace("\n", " ")
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    if max_len is not None and len(safe) > max_len:
        return safe[: max_len - 3] + "..."
    return safe


def _prepare_export_reviews_df(df: pd.DataFrame) -> pd.DataFrame:
    """Select clean review-level columns for tabular export."""
    desired = [
        "review_id",
        "product_name",
        "platform_name",
        "review_title",
        "review_description",
        "rating",
        "review_date",
        "sentiment_label",
        "confidence_score",
        "prob_positive",
        "prob_neutral",
        "prob_negative",
    ]
    existing = [c for c in desired if c in df.columns]
    return df[existing].copy()


def _prepare_summary_rows(summary: dict[str, Any]) -> list[tuple[str, str]]:
    """Format summary dictionary into ordered key-value pairs."""
    avg_rating = summary.get("average_rating")
    rating_str = f"{avg_rating:.2f} / 5.0" if avg_rating is not None else "N/A"
    return [
        ("Product Name", str(summary.get("product_name", "Unknown"))),
        ("Platform", str(summary.get("platform_name", "Unknown"))),
        ("Product URL", str(summary.get("product_url") or "N/A")),
        ("Data Source", str(summary.get("source_detail") or summary.get("source_type", "N/A"))),
        ("Model Used", str(summary.get("model_name", "N/A"))),
        ("Analyzed At", str(summary.get("created_at", "N/A"))),
        ("Total Reviews Analyzed", str(summary.get("total_reviews", 0))),
        ("Duplicates Removed", str(summary.get("duplicates_removed", 0))),
        ("Positive Reviews", f"{summary.get('positive_count', 0)} ({summary.get('positive_pct', 0.0):.1f}%)"),
        ("Negative Reviews", f"{summary.get('negative_count', 0)} ({summary.get('negative_pct', 0.0):.1f}%)"),
        ("Neutral Reviews", f"{summary.get('neutral_count', 0)} ({summary.get('neutral_pct', 0.0):.1f}%)"),
        ("Average Customer Rating", rating_str),
        ("Overall Sentiment Score (0-100)", f"{float(summary.get('overall_sentiment_score', 50.0)):.2f}"),
    ]


def export_csv_bytes(summary: dict[str, Any], df: pd.DataFrame) -> bytes:
    """Generate UTF-8 CSV bytes with summary metadata columns and review details."""
    export_df = _prepare_export_reviews_df(df)
    export_df.insert(0, "data_source", summary.get("source_detail") or summary.get("source_type", ""))
    export_df.insert(1, "overall_sentiment_score", summary.get("overall_sentiment_score", ""))
    return export_df.to_csv(index=False).encode("utf-8-sig")


def export_excel_bytes(summary: dict[str, Any], df: pd.DataFrame) -> bytes:
    """Generate an Excel (.xlsx) workbook with Summary and Reviews worksheets."""
    buffer = io.BytesIO()
    summary_df = pd.DataFrame(_prepare_summary_rows(summary), columns=["Metric", "Value"])
    reviews_df = _prepare_export_reviews_df(df)

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        reviews_df.to_excel(writer, sheet_name="Reviews", index=False)

        for sheet_name in ("Summary", "Reviews"):
            ws = writer.sheets[sheet_name]
            for column_cells in ws.columns:
                max_len = max((len(str(cell.value or "")) for cell in column_cells), default=10)
                ws.column_dimensions[column_cells[0].column_letter].width = min(max_len + 4, 55)

    buffer.seek(0)
    return buffer.getvalue()


def export_pdf_bytes(
    summary: dict[str, Any],
    df: pd.DataFrame,
    positive_keywords: list[tuple[str, int]] | None = None,
    negative_keywords: list[tuple[str, int]] | None = None,
) -> bytes:
    """Generate a formatted PDF sentiment analysis report using FPDF2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "E-Commerce Product Sentiment Analysis Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(
        0,
        6,
        _pdf_safe_text(
            f"Product: {summary.get('product_name', 'Unknown')} | Platform: {summary.get('platform_name', 'Unknown')}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # Summary Statistics
    pdf.set_text_color(20, 20, 20)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Summary Statistics & Provenance", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for key, val in _prepare_summary_rows(summary):
        pdf.cell(65, 6, _pdf_safe_text(key), border=1)
        pdf.cell(0, 6, _pdf_safe_text(val, max_len=85), border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    if positive_keywords or negative_keywords:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Top Extracted Keywords", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pos_str = ", ".join(f"{w} ({c})" for w, c in (positive_keywords or [])[:8]) or "None"
        neg_str = ", ".join(f"{w} ({c})" for w, c in (negative_keywords or [])[:8]) or "None"
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, _pdf_safe_text(f"Positive Keywords: {pos_str}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, _pdf_safe_text(f"Negative Keywords: {neg_str}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    # Review Sample Table (up to 40 reviews to keep PDF crisp)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Review-Level Sentiment Classifications", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(22, 6, "Sentiment", border=1)
    pdf.cell(18, 6, "Conf.", border=1)
    pdf.cell(16, 6, "Rating", border=1)
    pdf.cell(0, 6, "Review Excerpt", border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 8)
    for _, row in df.head(40).iterrows():
        sent = _pdf_safe_text(row.get("sentiment_label", ""))
        conf = f"{float(row.get('confidence_score', 0.0))*100:.1f}%"
        rat = (
            f"{float(row['rating']):.1f}"
            if row.get("rating") is not None and not pd.isna(row.get("rating"))
            else "N/A"
        )
        excerpt = _pdf_safe_text(
            row.get("review_description") or row.get("review_title") or "",
            max_len=82,
        )
        pdf.cell(22, 6, sent, border=1)
        pdf.cell(18, 6, conf, border=1)
        pdf.cell(16, 6, rat, border=1)
        pdf.cell(0, 6, excerpt, border=1, new_x="LMARGIN", new_y="NEXT")

    if len(df) > 40:
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, f"Showing first 40 of {len(df)} reviews. Export CSV or Excel for all rows.")

    raw_bytes = pdf.output()
    return bytes(raw_bytes)
