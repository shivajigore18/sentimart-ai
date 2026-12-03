"""Amazon India platform adapter."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from services.base_adapter import BasePlatformAdapter


class AmazonIndiaAdapter(BasePlatformAdapter):
    """Adapter for Amazon India product URLs (amazon.in / amzn.in)."""

    platform_name = "Amazon India"
    _ASIN_PATTERNS = (
        re.compile(r"/(?:dp|gp/product|product-reviews)/([A-Z0-9]{10})(?:[/?]|$)", re.I),
        re.compile(r"/([A-Z0-9]{10})(?:[/?]|$)", re.I),
    )

    def extract_product_id(self, url: str) -> str | None:
        """Extract 10-character Amazon ASIN if present in path or query string."""
        parsed = urlparse((url or "").strip())
        for pattern in self._ASIN_PATTERNS:
            match = pattern.search(parsed.path)
            if match:
                return match.group(1).upper()

        query = parse_qs(parsed.query)
        for key in ("asin", "ASIN"):
            if key in query and query[key]:
                candidate = query[key][0].strip().upper()
                if re.fullmatch(r"[A-Z0-9]{10}", candidate):
                    return candidate
        return None
