"""Flipkart platform adapter."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from services.base_adapter import BasePlatformAdapter


class FlipkartAdapter(BasePlatformAdapter):
    """Adapter for Flipkart product URLs."""

    platform_name = "Flipkart"
    _ITM_PATTERN = re.compile(r"/p/(itm[a-z0-9]+)", re.I)

    def extract_product_id(self, url: str) -> str | None:
        """Extract Flipkart `pid` query parameter or `itm...` listing identifier."""
        parsed = urlparse((url or "").strip())
        query = parse_qs(parsed.query)
        if "pid" in query and query["pid"]:
            return query["pid"][0].strip()

        match = self._ITM_PATTERN.search(parsed.path)
        if match:
            return match.group(1)
        return None
