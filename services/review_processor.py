"""Review ingestion, URL routing, CSV parsing, manual paste, and sample data."""

from __future__ import annotations

import io
import re
from typing import BinaryIO

import pandas as pd

from config.settings import SAMPLE_CSV_PATH
from services.amazon import AmazonIndiaAdapter
from services.base_adapter import (
    AdapterResult,
    BasePlatformAdapter,
    RawReview,
    RetrievalStatus,
    normalize_product_url,
    validate_url,
)
from services.flipkart import FlipkartAdapter
from services.meesho import MeeshoAdapter

ADAPTER_REGISTRY: dict[str, type[BasePlatformAdapter]] = {
    "Amazon India": AmazonIndiaAdapter,
    "Flipkart": FlipkartAdapter,
    "Meesho": MeeshoAdapter,
}

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "review_id": ("review_id", "id", "reviewid", "rev_id"),
    "review_title": (
        "review_title",
        "title",
        "headline",
        "summary",
        "subject",
        "review_heading",
        "heading",
    ),
    "review_description": (
        "review_description",
        "review_text",
        "review_body",
        "review",
        "description",
        "text",
        "comment",
        "comments",
        "body",
        "content",
        "feedback",
    ),
    "rating": ("rating", "stars", "star_rating", "score", "rate", "overall_rating"),
    "review_date": (
        "review_date",
        "date",
        "created_at",
        "timestamp",
        "reviewed_on",
        "review_time",
    ),
    "product_name": ("product_name", "product", "item_name", "item"),
    "platform_name": ("platform_name", "platform", "source", "marketplace", "site"),
}


def get_adapter_for_url(url: str) -> tuple[BasePlatformAdapter | None, AdapterResult | None]:
    """Validate a URL and return its platform adapter or an error AdapterResult."""
    normalized_url = normalize_product_url(url)
    is_valid, platform, message = validate_url(normalized_url)
    if not is_valid:
        status = (
            RetrievalStatus.UNSUPPORTED_PLATFORM
            if "Unsupported website" in message
            else RetrievalStatus.INVALID_URL
        )
        return None, AdapterResult(
            status=status,
            platform=platform or "Unknown",
            product_url=normalized_url,
            source_type="url_validation",
            source_detail="URL Validator",
            message=message,
        )

    adapter_cls = ADAPTER_REGISTRY.get(platform or "")
    if adapter_cls is None:
        return None, AdapterResult(
            status=RetrievalStatus.UNSUPPORTED_PLATFORM,
            platform=platform or "Unknown",
            product_url=normalized_url,
            source_type="url_validation",
            source_detail="URL Validator",
            message=f"No adapter registered for platform '{platform}'.",
        )
    return adapter_cls(), None


def analyze_product_url(url: str) -> AdapterResult:
    """Validate URL, identify platform, and execute permitted review/metadata retrieval."""
    normalized_url = normalize_product_url(url)
    adapter, error_result = get_adapter_for_url(normalized_url)
    if error_result is not None or adapter is None:
        return error_result  # type: ignore[return-value]
    return adapter.fetch_public_metadata_and_reviews(normalized_url)


def _resolve_column_mapping(columns: list[str]) -> dict[str, str]:
    """Map actual CSV column headers to standard review schema fields."""
    normalized = {col.strip().lower().replace(" ", "_"): col for col in columns}
    resolved: dict[str, str] = {}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                resolved[target] = normalized[alias]
                break
    return resolved


def _parse_rating(value: object) -> float | None:
    """Parse numeric star rating in [1.0, 5.0] safely."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a", "-"}:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    val = float(match.group(1))
    if 1.0 <= val <= 5.0:
        return round(val, 2)
    return None


def _parse_date(value: object) -> str | None:
    """Normalize review date to YYYY-MM-DD when parseable."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a"}:
        return None
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _read_csv_flexible(file_obj: BinaryIO | io.BytesIO | str) -> pd.DataFrame:
    """Read CSV bytes/file safely across common UTF-8 and Windows encodings."""
    if isinstance(file_obj, str):
        try:
            return pd.read_csv(file_obj)
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Malformed CSV formatting: {exc}") from exc

    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    raw_bytes = file_obj.read()
    if not raw_bytes:
        raise ValueError("The uploaded CSV file is empty.")

    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file contains no data.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Malformed CSV formatting: {exc}") from exc
    raise ValueError(f"Could not decode CSV file encoding: {last_exc}")


def parse_uploaded_csv(
    file_obj: BinaryIO | io.BytesIO | str,
    default_product_name: str = "Uploaded Product",
    default_platform: str = "Custom / CSV",
) -> tuple[list[RawReview], dict[str, str]]:
    """
    Parse a CSV file into RawReview objects.

    Returns (reviews, metadata) where metadata includes detected columns and warnings.
    """
    df = _read_csv_flexible(file_obj)
    if df.empty:
        raise ValueError("The uploaded CSV file contains no rows.")

    mapping = _resolve_column_mapping(list(df.columns))
    if "review_description" not in mapping and "review_title" not in mapping:
        raise ValueError(
            "CSV must include a review text column such as "
            "'review_description', 'review', 'text', or 'comment'."
        )

    reviews: list[RawReview] = []
    for idx, row in df.iterrows():
        title_col = mapping.get("review_title")
        desc_col = mapping.get("review_description")

        title = ""
        if title_col and not pd.isna(row[title_col]):
            title = str(row[title_col]).strip()

        desc = ""
        if desc_col and not pd.isna(row[desc_col]):
            desc = str(row[desc_col]).strip()

        if not title and not desc:
            continue

        rev_id_col = mapping.get("review_id")
        rev_id = (
            str(row[rev_id_col]).strip()
            if rev_id_col and not pd.isna(row[rev_id_col])
            else f"CSV-{idx + 1}"
        )

        rating = _parse_rating(row[mapping["rating"]]) if "rating" in mapping else None
        review_date = (
            _parse_date(row[mapping["review_date"]]) if "review_date" in mapping else None
        )

        prod_col = mapping.get("product_name")
        prod_name = (
            str(row[prod_col]).strip()
            if prod_col and not pd.isna(row[prod_col]) and str(row[prod_col]).strip()
            else default_product_name
        )

        plat_col = mapping.get("platform_name")
        plat_name = (
            str(row[plat_col]).strip()
            if plat_col and not pd.isna(row[plat_col]) and str(row[plat_col]).strip()
            else default_platform
        )

        reviews.append(
            RawReview(
                review_id=rev_id,
                review_title=title,
                review_description=desc,
                rating=rating,
                review_date=review_date,
                product_name=prod_name,
                platform_name=plat_name,
            )
        )

    if not reviews:
        raise ValueError("No valid non-empty review text rows were found in the CSV.")

    return reviews, {
        "source_type": "csv_upload",
        "source_detail": "User Uploaded CSV File",
        "rows_parsed": str(len(reviews)),
    }


def parse_manual_reviews(
    raw_text: str,
    product_name: str = "Manual Product Entry",
    platform_name: str = "Manual Input",
) -> list[RawReview]:
    """
    Parse manually pasted multi-review text.

    Supports blocks separated by '---' or blank lines, or single lines if no
    block separators exist. Optional leading rating syntax like '[5]' or '4★ |'.
    """
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Please paste at least one customer review.")

    if "---" in cleaned:
        chunks = [c.strip() for c in cleaned.split("---") if c.strip()]
    elif "\n\n" in cleaned:
        chunks = [c.strip() for c in re.split(r"\n\s*\n", cleaned) if c.strip()]
    else:
        chunks = [line.strip() for line in cleaned.splitlines() if line.strip()]

    reviews: list[RawReview] = []
    rating_prefix = re.compile(r"^(?:\[(\d(?:\.\d)?)\s*★?\]|(\d(?:\.\d)?)\s*(?:★|stars?)\s*[|:-])\s*(.+)$", re.I | re.S)

    for idx, chunk in enumerate(chunks, start=1):
        rating = None
        body = chunk
        match = rating_prefix.match(chunk)
        if match:
            raw_rating = match.group(1) or match.group(2)
            rating = _parse_rating(raw_rating)
            body = match.group(3).strip()
        if not body:
            continue

        reviews.append(
            RawReview(
                review_id=f"MAN-{idx}",
                review_title="",
                review_description=body,
                rating=rating,
                review_date=None,
                product_name=product_name.strip() or "Manual Product Entry",
                platform_name=platform_name.strip() or "Manual Input",
            )
        )

    if not reviews:
        raise ValueError("Could not extract any non-empty reviews from the pasted text.")
    return reviews


def list_sample_products() -> list[dict[str, str]]:
    """Return available products in the built-in labeled sample CSV dataset."""
    if not SAMPLE_CSV_PATH.exists():
        return []
    df = pd.read_csv(SAMPLE_CSV_PATH)
    grouped = (
        df.groupby(["product_name", "platform_name"], as_index=False)
        .size()
        .rename(columns={"size": "review_count"})
    )
    return [
        {
            "product_name": str(row["product_name"]),
            "platform_name": str(row["platform_name"]),
            "review_count": str(row["review_count"]),
        }
        for _, row in grouped.iterrows()
    ]


def load_sample_reviews(product_name: str | None = None) -> list[RawReview]:
    """Load reviews from `data/sample_reviews.csv`, optionally filtered by product."""
    if not SAMPLE_CSV_PATH.exists():
        raise FileNotFoundError(f"Sample dataset not found at {SAMPLE_CSV_PATH}")

    df = pd.read_csv(SAMPLE_CSV_PATH)
    if product_name:
        df = df[df["product_name"] == product_name]
    if df.empty:
        raise ValueError(f"No sample reviews found for '{product_name}'.")

    reviews: list[RawReview] = []
    for _, row in df.iterrows():
        reviews.append(
            RawReview(
                review_id=str(row.get("review_id") or ""),
                review_title="" if pd.isna(row.get("review_title")) else str(row["review_title"]),
                review_description=""
                if pd.isna(row.get("review_description"))
                else str(row["review_description"]),
                rating=_parse_rating(row.get("rating")),
                review_date=_parse_date(row.get("review_date")),
                product_name=str(row.get("product_name") or "Sample Product"),
                platform_name=str(row.get("platform_name") or "Sample Dataset"),
            )
        )
    return reviews


def get_csv_template_bytes() -> bytes:
    """Return a clean downloadable CSV template with standard review columns."""
    template = pd.DataFrame(
        [
            {
                "review_title": "Great battery life",
                "review_text": "Sound quality is clear and comfortable for daily use.",
                "rating": 5,
                "review_date": "2026-10-01",
            },
            {
                "review_title": "Average mic",
                "review_text": "Music is good but microphone is average during calls.",
                "rating": 3,
                "review_date": "2026-10-05",
            },
        ]
    )
    return template.to_csv(index=False).encode("utf-8")
