"""Meesho platform adapter."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from services.base_adapter import BasePlatformAdapter


class MeeshoAdapter(BasePlatformAdapter):
    """Adapter for Meesho product URLs."""

    platform_name = "Meesho"
    _ID_PATTERN = re.compile(r"/p/([a-z0-9]+)", re.I)

    def extract_product_id(self, url: str) -> str | None:
        """Extract Meesho product code from `/p/<id>` path."""
        parsed = urlparse((url or "").strip())
        match = self._ID_PATTERN.search(parsed.path)
        if match:
            return match.group(1)
        return None
