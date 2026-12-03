"""Optional Apify Actors provider supporting Amazon India, Flipkart, and Meesho."""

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

_ACTOR_ENV_BY_PLATFORM: dict[str, str] = {
    "Amazon India": "APIFY_AMAZON_ACTOR_ID",
    "Flipkart": "APIFY_FLIPKART_ACTOR_ID",
    "Meesho": "APIFY_MEESHO_ACTOR_ID",
}


class ApifyProvider(BaseReviewProvider):
    """
    Optional Apify Store Actor provider.

    Free tier: $5/mo recurring credits (no card); paid plans from $19/mo + Actor fees.
    """

    provider_name = "Apify Store Actor"
    supported_platforms = ("Amazon India", "Flipkart", "Meesho")
    requires_api_key = True
    pricing_summary = "$5/mo free credits; paid plans from $19/mo + actor fees"

    def _get_actor_id(self, platform: str) -> str:
        env_key = _ACTOR_ENV_BY_PLATFORM.get(platform, "")
        return get_config_value(env_key) if env_key else ""

    def is_configured(self, platform: str | None = None) -> bool:
        token = get_config_value("APIFY_API_TOKEN")
        if not token:
            return False
        if platform:
            return bool(self._get_actor_id(platform))
        return any(bool(self._get_actor_id(p)) for p in self.supported_platforms)

    def _run_actor(
        self, product_url: str, platform: str
    ) -> tuple[list[dict] | None, int | None, int | None, str]:
        token = get_config_value("APIFY_API_TOKEN")
        actor_id = self._get_actor_id(platform)
        if not token or not actor_id:
            return None, None, None, f"Apify Actor is not configured for {platform}."

        endpoint = f"https://api.apify.com/v2/acts/{actor_id}/run-sync-get-dataset-items"
        try:
            resp = requests.post(
                endpoint,
                params={"token": token},
                json={"url": product_url, "startUrls": [{"url": product_url}], "maxReviews": 100},
                timeout=max(settings.http_timeout_seconds, 20),
            )
        except requests.Timeout:
            return None, None, None, f"Apify Actor timed out for {platform}."
        except requests.RequestException as exc:
            return None, None, None, f"Apify network error: {exc}"

        if resp.status_code not in {200, 201}:
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            return None, resp.status_code, retry_after, f"Apify returned HTTP {resp.status_code}."

        try:
            items = resp.json()
        except ValueError:
            return None, resp.status_code, None, "Apify returned invalid JSON dataset items."

        if not isinstance(items, list):
            return None, resp.status_code, None, "Unexpected Apify response format."
        return items, resp.status_code, None, "OK"

    def fetch_product_metadata(
        self, product_url: str, platform: str, product_id: str | None
    ) -> ProductMetadata:
        items, status_code, retry_after, msg = self._run_actor(product_url, platform)
        if items is None:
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

        first = items[0] if items and isinstance(items[0], dict) else {}
        title = str(first.get("product_name") or first.get("productTitle") or first.get("title") or "").strip()
        image = str(first.get("product_image_url") or first.get("image") or first.get("thumbnailUrl") or "").strip()
        return ProductMetadata(
            status=RetrievalStatus.SUCCESS,
            platform=platform,
            product_id=product_id,
            product_name=title or UNVERIFIED_PRODUCT_NAME,
            product_image_url=image if is_valid_http_url(image) else "",
            product_url=product_url,
            metadata_verified=bool(title),
            source_provider=self.provider_name,
            http_status=status_code,
            message=f"Identified product via Apify ({platform}).",
        )

    def fetch_reviews(
        self,
        product_url: str,
        platform: str,
        product_id: str | None,
        product_name: str = "",
    ) -> ProviderReviewResult:
        items, status_code, retry_after, msg = self._run_actor(product_url, platform)
        if items is None:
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
                source_detail=f"Apify ({platform})",
                http_status=status_code,
                retry_after_seconds=retry_after,
                message=msg,
            )

        first = items[0] if items and isinstance(items[0], dict) else {}
        resolved_name = str(
            first.get("product_name")
            or first.get("productTitle")
            or product_name
            or f"{platform} Product"
        ).strip()
        reviews = normalize_review_items(
            items, product_name=resolved_name, platform_name=platform, prefix="APF"
        )
        if not reviews:
            return ProviderReviewResult(
                status=RetrievalStatus.MISSING_REVIEWS,
                provider_name=self.provider_name,
                source_type="authorized_api",
                source_detail=f"Apify ({platform})",
                product_name=resolved_name,
                http_status=status_code,
                message=f"Apify Actor returned zero reviews for this {platform} product.",
            )

        return ProviderReviewResult(
            status=RetrievalStatus.SUCCESS,
            provider_name=self.provider_name,
            source_type="authorized_api",
            source_detail=f"Apify ({platform})",
            reviews=reviews,
            product_name=resolved_name,
            http_status=status_code,
            message=f"Retrieved {len(reviews)} reviews via Apify ({platform}).",
        )
