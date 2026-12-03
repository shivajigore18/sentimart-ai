"""Custom authorized JSON review feed provider."""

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


class AuthorizedFeedProvider(BaseReviewProvider):
    """Provider backed by a user-configured authorized JSON review endpoint."""

    provider_name = "Authorized Review Feed"
    supported_platforms = ("Amazon India", "Flipkart", "Meesho")
    requires_api_key = False
    pricing_summary = "Free (user-hosted or authorized endpoint)"

    def is_configured(self, platform: str | None = None) -> bool:
        if platform and not self.supports_platform(platform):
            return False
        return bool(get_config_value("AUTHORIZED_REVIEW_FEED_URL"))

    def _call_feed(
        self, product_url: str, platform: str, product_id: str | None
    ) -> tuple[dict | None, int | None, int | None, str]:
        feed_url = get_config_value("AUTHORIZED_REVIEW_FEED_URL")
        token = get_config_value("AUTHORIZED_REVIEW_FEED_TOKEN")
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            resp = requests.get(
                feed_url,
                params={
                    "platform": platform,
                    "product_id": product_id or "",
                    "product_url": product_url,
                },
                headers=headers,
                timeout=settings.http_timeout_seconds,
            )
        except requests.Timeout:
            return None, None, None, "Authorized review feed timed out."
        except requests.RequestException as exc:
            return None, None, None, f"Authorized review feed network error: {exc}"

        if resp.status_code != 200:
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            return (
                None,
                resp.status_code,
                retry_after,
                f"Authorized review feed returned HTTP {resp.status_code}.",
            )

        try:
            return resp.json(), 200, None, "OK"
        except ValueError:
            return None, 200, None, "Authorized review feed did not return valid JSON."

    def fetch_product_metadata(
        self, product_url: str, platform: str, product_id: str | None
    ) -> ProductMetadata:
        payload, status_code, retry_after, msg = self._call_feed(
            product_url, platform, product_id
        )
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

        title = str(payload.get("product_name") or "").strip()
        image = str(payload.get("product_image_url") or payload.get("image") or "").strip()
        return ProductMetadata(
            status=RetrievalStatus.SUCCESS,
            platform=platform,
            product_id=str(payload.get("product_id") or product_id or "") or None,
            product_name=title or UNVERIFIED_PRODUCT_NAME,
            product_image_url=image if is_valid_http_url(image) else "",
            product_url=product_url,
            metadata_verified=bool(title),
            source_provider=self.provider_name,
            http_status=200,
            message="Identified product from configured Authorized Review Feed.",
        )

    def fetch_reviews(
        self,
        product_url: str,
        platform: str,
        product_id: str | None,
        product_name: str = "",
    ) -> ProviderReviewResult:
        payload, status_code, retry_after, msg = self._call_feed(
            product_url, platform, product_id
        )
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
                source_detail="Configured Authorized Review Feed",
                http_status=status_code,
                retry_after_seconds=retry_after,
                message=msg,
            )

        resolved_name = str(payload.get("product_name") or product_name or f"{platform} Product")
        reviews = normalize_review_items(
            payload.get("reviews") or [],
            product_name=resolved_name,
            platform_name=platform,
            prefix="FEED",
        )
        if not reviews:
            return ProviderReviewResult(
                status=RetrievalStatus.MISSING_REVIEWS,
                provider_name=self.provider_name,
                source_type="authorized_api",
                source_detail="Configured Authorized Review Feed",
                product_name=resolved_name,
                http_status=200,
                message="Authorized review feed returned zero reviews for this product.",
            )

        return ProviderReviewResult(
            status=RetrievalStatus.SUCCESS,
            provider_name=self.provider_name,
            source_type="authorized_api",
            source_detail="Configured Authorized Review Feed",
            reviews=reviews,
            product_name=resolved_name,
            http_status=200,
            message=f"Retrieved {len(reviews)} reviews from Authorized Review Feed.",
        )
