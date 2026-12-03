"""Optional Rainforest API provider for Amazon India metadata and reviews."""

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


class RainforestProvider(BaseReviewProvider):
    """
    Optional Rainforest API (`amazon_domain=amazon.in`) adapter.

    Trial: 100 free requests; requires paid subscription afterwards (~$18-$59/mo).
    Amazon India only (no Flipkart or Meesho support).
    """

    provider_name = "Rainforest API (Amazon India)"
    supported_platforms = ("Amazon India",)
    requires_api_key = True
    pricing_summary = "100 free trial credits; paid plans from ~$18-$59/mo"
    _ENDPOINT = "https://api.rainforestapi.com/request"

    def is_configured(self, platform: str | None = None) -> bool:
        if platform and not self.supports_platform(platform):
            return False
        return bool(get_config_value("RAINFOREST_API_KEY"))

    def _query(
        self, req_type: str, asin: str | None
    ) -> tuple[dict | None, int | None, int | None, str]:
        api_key = get_config_value("RAINFOREST_API_KEY")
        if not asin:
            return None, None, None, "Rainforest API requires a valid 10-character Amazon ASIN."

        try:
            resp = requests.get(
                self._ENDPOINT,
                params={
                    "api_key": api_key,
                    "type": req_type,
                    "amazon_domain": "amazon.in",
                    "asin": asin,
                },
                timeout=settings.http_timeout_seconds,
            )
        except requests.Timeout:
            return None, None, None, "Rainforest API request timed out."
        except requests.RequestException as exc:
            return None, None, None, f"Rainforest API network error: {exc}"

        if resp.status_code != 200:
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            return None, resp.status_code, retry_after, f"Rainforest API returned HTTP {resp.status_code}."

        try:
            payload = resp.json()
        except ValueError:
            return None, 200, None, "Rainforest API returned invalid JSON."

        req_info = payload.get("request_info") or {}
        if req_info.get("success") is False:
            return None, 200, None, str(req_info.get("message") or "Rainforest API request failed.")
        return payload, 200, None, "OK"

    def fetch_product_metadata(
        self, product_url: str, platform: str, product_id: str | None
    ) -> ProductMetadata:
        payload, status_code, retry_after, msg = self._query("product", product_id)
        if payload is None:
            status = (
                RetrievalStatus.RESTRICTED_ACCESS
                if status_code in {401, 402, 403, 429}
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

        prod = payload.get("product") or {}
        title = str(prod.get("title") or "").strip()
        main_img = prod.get("main_image") or {}
        image_url = str(
            main_img.get("link") if isinstance(main_img, dict) else main_img or ""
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
            message="Identified product via Rainforest API (Amazon India).",
        )

    def fetch_reviews(
        self,
        product_url: str,
        platform: str,
        product_id: str | None,
        product_name: str = "",
    ) -> ProviderReviewResult:
        payload, status_code, retry_after, msg = self._query("reviews", product_id)
        if payload is None:
            status = (
                RetrievalStatus.RESTRICTED_ACCESS
                if status_code in {401, 402, 403, 429}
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
                source_detail="Rainforest API (Amazon India)",
                http_status=status_code,
                retry_after_seconds=retry_after,
                message=msg,
            )

        prod = payload.get("product") or {}
        resolved_name = str(prod.get("title") or product_name or "Amazon India Product").strip()
        raw_reviews = payload.get("reviews") or []
        flat_items = []
        for idx, item in enumerate(raw_reviews, start=1):
            if not isinstance(item, dict):
                continue
            date_obj = item.get("date")
            date_str = (
                date_obj.get("utc") or date_obj.get("raw")
                if isinstance(date_obj, dict)
                else date_obj
            )
            flat_items.append(
                {
                    "review_id": item.get("id") or f"RF-{idx}",
                    "review_title": item.get("title") or "",
                    "review_description": item.get("body") or item.get("text") or "",
                    "rating": item.get("rating"),
                    "review_date": date_str or "",
                }
            )

        reviews = normalize_review_items(
            flat_items, product_name=resolved_name, platform_name=platform, prefix="RF"
        )
        if not reviews:
            return ProviderReviewResult(
                status=RetrievalStatus.MISSING_REVIEWS,
                provider_name=self.provider_name,
                source_type="authorized_api",
                source_detail="Rainforest API (Amazon India)",
                product_name=resolved_name,
                http_status=200,
                message="Rainforest API returned zero reviews for this product.",
            )

        return ProviderReviewResult(
            status=RetrievalStatus.SUCCESS,
            provider_name=self.provider_name,
            source_type="authorized_api",
            source_detail="Rainforest API (Amazon India)",
            reviews=reviews,
            product_name=resolved_name,
            http_status=200,
            message=f"Retrieved {len(reviews)} reviews via Rainforest API.",
        )
