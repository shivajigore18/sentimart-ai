"""Optional SerpApi provider for Amazon India product metadata and reviews."""

from __future__ import annotations

import requests

from config.settings import settings
from services.base_adapter import RetrievalStatus, is_valid_http_url, parse_retry_after
from services.providers.base import (
    UNVERIFIED_PRODUCT_NAME,
    BaseReviewProvider,
    ProductMetadata,
    ProviderReviewResult,
    get_config_value,
    normalize_review_items,
)


class SerpApiProvider(BaseReviewProvider):
    """
    Optional SerpApi (`engine=amazon_product`, `amazon_domain=amazon.in`) adapter.

    Free tier: 250 searches/month (no credit card); paid plans from $25/mo.
    Does not support native Flipkart or Meesho review endpoints.
    """

    provider_name = "SerpApi (Amazon India)"
    supported_platforms = ("Amazon India",)
    requires_api_key = True
    pricing_summary = "250 free searches/mo; paid plans from $25/mo"
    _ENDPOINT = "https://serpapi.com/search.json"

    def is_configured(self, platform: str | None = None) -> bool:
        if platform and not self.supports_platform(platform):
            return False
        return bool(get_config_value("SERPAPI_API_KEY"))

    def _query(self, asin: str | None) -> tuple[dict | None, int | None, int | None, str]:
        api_key = get_config_value("SERPAPI_API_KEY")
        if not asin:
            return None, None, None, "SerpApi Amazon Product engine requires a valid 10-character ASIN."

        try:
            resp = requests.get(
                self._ENDPOINT,
                params={
                    "engine": "amazon_product",
                    "asin": asin,
                    "amazon_domain": "amazon.in",
                    "api_key": api_key,
                },
                timeout=settings.http_timeout_seconds,
            )
        except requests.Timeout:
            return None, None, None, "SerpApi request timed out."
        except requests.RequestException as exc:
            return None, None, None, f"SerpApi network error: {exc}"

        if resp.status_code != 200:
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            return None, resp.status_code, retry_after, f"SerpApi returned HTTP {resp.status_code}."

        try:
            payload = resp.json()
        except ValueError:
            return None, 200, None, "SerpApi returned invalid JSON."

        if payload.get("error"):
            return None, 200, None, f"SerpApi error: {payload['error']}"
        return payload, 200, None, "OK"

    def fetch_product_metadata(
        self, product_url: str, platform: str, product_id: str | None
    ) -> ProductMetadata:
        payload, status_code, retry_after, msg = self._query(product_id)
        if payload is None:
            status = (
                RetrievalStatus.RESTRICTED_ACCESS
                if status_code in {401, 403, 429}
                else (
                    RetrievalStatus.NETWORK_ERROR
                    if status_code is None
                    else RetrievalStatus.UNAVAILABLE
                )
            )
            return ProductMetadata(
                status=status,
                platform=platform,
                product_id=product_id,
                product_name=UNVERIFIED_PRODUCT_NAME,
                product_url=product_url,
                metadata_verified=False,
                source_provider=self.provider_name,
                http_status=status_code,
                retry_after_seconds=retry_after,
                message=msg,
            )

        prod_results = payload.get("product_results") or {}
        title = str(prod_results.get("title") or "").strip()
        thumbs = prod_results.get("thumbnails") or []
        image_url = str(
            prod_results.get("main_image")
            or (thumbs[0] if isinstance(thumbs, list) and thumbs else "")
            or ""
        ).strip()

        return ProductMetadata(
            status=RetrievalStatus.SUCCESS,
            platform=platform,
            product_id=product_id,
            product_name=title or UNVERIFIED_PRODUCT_NAME,
            product_image_url=image_url if is_valid_http_url(image_url) else "",
            product_url=product_url,
            metadata_verified=bool(title),
            source_provider=self.provider_name,
            http_status=200,
            message="Identified product via SerpApi (Amazon India).",
        )

    def fetch_reviews(
        self,
        product_url: str,
        platform: str,
        product_id: str | None,
        product_name: str = "",
    ) -> ProviderReviewResult:
        payload, status_code, retry_after, msg = self._query(product_id)
        if payload is None:
            status = (
                RetrievalStatus.RESTRICTED_ACCESS
                if status_code in {401, 403, 429}
                else (
                    RetrievalStatus.NETWORK_ERROR
                    if status_code is None
                    else RetrievalStatus.UNAVAILABLE
                )
            )
            return ProviderReviewResult(
                status=status,
                provider_name=self.provider_name,
                source_type="authorized_api",
                source_detail="SerpApi (Amazon India)",
                http_status=status_code,
                retry_after_seconds=retry_after,
                message=msg,
            )

        prod_results = payload.get("product_results") or {}
        resolved_name = str(prod_results.get("title") or product_name or "Amazon India Product").strip()
        rev_info = payload.get("reviews_information") or {}
        raw_reviews = (
            rev_info.get("reviews")
            or rev_info.get("top_reviews")
            or payload.get("reviews")
            or []
        )
        # Flatten nested author/review fields when present
        flat_items = []
        for idx, item in enumerate(raw_reviews, start=1):
            if not isinstance(item, dict):
                continue
            flat_items.append(
                {
                    "review_id": item.get("id") or f"SERP-{idx}",
                    "review_title": item.get("title") or "",
                    "review_description": item.get("text") or item.get("body") or item.get("snippet") or "",
                    "rating": item.get("rating"),
                    "review_date": item.get("date") or "",
                }
            )

        reviews = normalize_review_items(
            flat_items, product_name=resolved_name, platform_name=platform, prefix="SERP"
        )
        if not reviews:
            return ProviderReviewResult(
                status=RetrievalStatus.MISSING_REVIEWS,
                provider_name=self.provider_name,
                source_type="authorized_api",
                source_detail="SerpApi (Amazon India)",
                product_name=resolved_name,
                http_status=200,
                message="SerpApi returned product metadata but zero customer reviews.",
            )

        return ProviderReviewResult(
            status=RetrievalStatus.SUCCESS,
            provider_name=self.provider_name,
            source_type="authorized_api",
            source_detail="SerpApi (Amazon India)",
            reviews=reviews,
            product_name=resolved_name,
            http_status=200,
            message=f"Retrieved {len(reviews)} reviews via SerpApi (Amazon India).",
        )
