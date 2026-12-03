"""Base interfaces, dataclasses, and secret helpers for ReviewProvider plugins."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from services.base_adapter import RawReview, RetrievalStatus

UNVERIFIED_PRODUCT_NAME = "Product details could not be verified"


def get_config_value(key: str, default: str = "") -> str:
    """Read configuration from environment variables or Streamlit secrets safely."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def parse_float_rating(value: Any) -> float | None:
    """Convert heterogeneous provider rating payloads into a valid 1.0-5.0 float."""
    if value is None or value == "":
        return None
    try:
        num = float(str(value).split()[0].replace("/5", ""))
    except (TypeError, ValueError):
        return None
    if 1.0 <= num <= 5.0:
        return round(num, 2)
    return None


def normalize_review_items(
    raw_items: list[dict[str, Any]],
    product_name: str,
    platform_name: str,
    prefix: str = "API",
) -> list[RawReview]:
    """Normalize provider JSON review dictionaries into RawReview dataclasses."""
    reviews: list[RawReview] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            continue
        desc = str(
            item.get("review_description")
            or item.get("body")
            or item.get("text")
            or item.get("reviewText")
            or item.get("comment")
            or item.get("review")
            or ""
        ).strip()
        title = str(
            item.get("review_title")
            or item.get("title")
            or item.get("headline")
            or item.get("summary")
            or ""
        ).strip()
        if not desc and not title:
            continue
        rating = parse_float_rating(
            item.get("rating")
            or item.get("stars")
            or item.get("star_rating")
            or item.get("score")
        )
        date_val = str(
            item.get("review_date")
            or item.get("date")
            or item.get("date_utc")
            or item.get("created_at")
            or item.get("timestamp")
            or ""
        ).strip()
        reviews.append(
            RawReview(
                review_id=str(item.get("review_id") or item.get("id") or f"{prefix}-{idx}"),
                review_title=title,
                review_description=desc,
                rating=rating,
                review_date=date_val or None,
                product_name=str(item.get("product_name") or product_name),
                platform_name=platform_name,
            )
        )
    return reviews


@dataclass
class ProductMetadata:
    """Identified product details shown on the Product Confirmation screen."""

    status: RetrievalStatus
    platform: str
    product_id: str | None = None
    product_name: str = UNVERIFIED_PRODUCT_NAME
    product_image_url: str = ""
    product_url: str = ""
    metadata_verified: bool = False
    url_slug_hint: str = ""
    source_provider: str = ""
    message: str = ""
    http_status: int | None = None
    retry_after_seconds: int | None = None


@dataclass
class ProviderReviewResult:
    """Structured review retrieval result returned by a ReviewProvider."""

    status: RetrievalStatus
    provider_name: str
    source_type: str
    source_detail: str
    platform: str = ""
    reviews: list[RawReview] = field(default_factory=list)
    product_name: str = ""
    product_image_url: str = ""
    message: str = ""
    http_status: int | None = None
    retry_after_seconds: int | None = None


class BaseReviewProvider(ABC):
    """Abstract interface for modular product metadata and review providers."""

    provider_name: str = ""
    supported_platforms: tuple[str, ...] = ()
    requires_api_key: bool = True
    pricing_summary: str = ""

    def supports_platform(self, platform: str) -> bool:
        """Return True if this provider supports the given marketplace."""
        return platform in self.supported_platforms

    @abstractmethod
    def is_configured(self, platform: str | None = None) -> bool:
        """Return True if required credentials/settings exist for the target platform."""

    @abstractmethod
    def fetch_product_metadata(
        self, product_url: str, platform: str, product_id: str | None
    ) -> ProductMetadata:
        """Identify exact product title, image, and verification status."""

    @abstractmethod
    def fetch_reviews(
        self,
        product_url: str,
        platform: str,
        product_id: str | None,
        product_name: str = "",
    ) -> ProviderReviewResult:
        """Retrieve customer reviews via this provider when authorized and configured."""
