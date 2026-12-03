"""Flipkart platform adapter."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

import requests

from config.settings import settings
from services.base_adapter import BasePlatformAdapter


class FlipkartAdapter(BasePlatformAdapter):
    """Adapter for Flipkart product URLs and optional official Affiliate metadata API."""

    platform_name = "Flipkart"
    _ITM_PATTERN = re.compile(r"/p/(itm[a-z0-9]+)", re.I)
    _SHORT_CODE_PATTERN = re.compile(r"^/(?:s|dl)/([a-z0-9]+)$", re.I)
    _AFFILIATE_PRODUCT_URL = "https://affiliate-api.flipkart.net/affiliate/1.0/product.json"
    extra_anti_bot_markers = (
        "you are not authorized",
        "too many requests",
        "unusual traffic",
        "please verify you are not a robot",
    )

    def extract_product_id(self, url: str) -> str | None:
        """Extract Flipkart `pid`, `itm...` listing ID, or short-link share code."""
        parsed = urlparse((url or "").strip())
        query = parse_qs(parsed.query)
        if "pid" in query and query["pid"]:
            return query["pid"][0].strip()

        match = self._ITM_PATTERN.search(parsed.path)
        if match:
            return match.group(1)

        short_match = self._SHORT_CODE_PATTERN.match(parsed.path.rstrip("/"))
        if short_match:
            return short_match.group(1)
        return None

    def enrich_permitted_metadata(
        self, product_url: str, product_id: str | None
    ) -> str | None:
        """
        Query the official Flipkart Affiliate product metadata API when configured.

        Note: The Affiliate API provides catalog metadata (title) only, not customer reviews.
        """
        if not (
            product_id
            and settings.flipkart_affiliate_id
            and settings.flipkart_affiliate_token
        ):
            return None

        headers = {
            "Fk-Affiliate-Id": settings.flipkart_affiliate_id,
            "Fk-Affiliate-Token": settings.flipkart_affiliate_token,
            "Accept": "application/json",
        }
        try:
            resp = self._http_get_with_transient_retry(
                self._AFFILIATE_PRODUCT_URL,
                headers=headers,
                params={"id": product_id},
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
            base_info = payload.get("productBaseInfoV1") or {}
            title = str(base_info.get("title") or "").strip()
            return title or None
        except (requests.RequestException, ValueError):
            return None
