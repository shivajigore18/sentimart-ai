"""Permitted public metadata provider (zero-cost, no CAPTCHA/anti-bot bypass)."""

from __future__ import annotations

from services.base_adapter import AdapterResult, RetrievalStatus
from services.providers.base import (
    UNVERIFIED_PRODUCT_NAME,
    BaseReviewProvider,
    ProductMetadata,
    ProviderReviewResult,
)
from services.review_processor import ADAPTER_REGISTRY


class PublicMetadataProvider(BaseReviewProvider):
    """
    Zero-cost public metadata & JSON-LD provider.

    Performs a single polite HTTP check without bypassing CAPTCHAs, logins, or
    rate limits, and never invents a product name when metadata is blocked.
    """

    provider_name = "Public Marketplace Metadata"
    supported_platforms = ("Amazon India", "Flipkart", "Meesho")
    requires_api_key = False
    pricing_summary = "Free (₹0, public OpenGraph / JSON-LD only)"

    def __init__(self) -> None:
        self._last_adapter_cache: dict[str, AdapterResult] = {}

    def is_configured(self, platform: str | None = None) -> bool:
        return True if (platform is None or self.supports_platform(platform)) else False

    def _run_adapter(self, product_url: str, platform: str) -> AdapterResult:
        adapter_cls = ADAPTER_REGISTRY.get(platform)
        if adapter_cls is None:
            return AdapterResult(
                status=RetrievalStatus.UNSUPPORTED_PLATFORM,
                platform=platform,
                product_url=product_url,
                message=f"Unsupported platform: {platform}",
            )
        adapter = adapter_cls()
        res = adapter.fetch_public_metadata_and_reviews(product_url)
        self._last_adapter_cache[product_url] = res
        return res

    def fetch_product_metadata(
        self, product_url: str, platform: str, product_id: str | None
    ) -> ProductMetadata:
        res = self._run_adapter(product_url, platform)
        resolved_id = res.product_id or product_id

        # Extract optional unverified URL slug hint (never shown as verified product name)
        slug_hint = ""
        if (
            not res.metadata_verified
            and res.product_name
            and not res.product_name.startswith(f"{platform} Product")
        ):
            slug_hint = res.product_name

        if res.metadata_verified and res.product_name:
            display_name = res.product_name
            verified = True
        else:
            display_name = UNVERIFIED_PRODUCT_NAME
            verified = False

        return ProductMetadata(
            status=res.status,
            platform=platform,
            product_id=resolved_id,
            product_name=display_name,
            product_image_url=res.product_image_url,
            product_url=res.product_url or product_url,
            metadata_verified=verified,
            url_slug_hint=slug_hint,
            source_provider=self.provider_name,
            message=res.message,
            http_status=res.http_status,
            retry_after_seconds=res.retry_after_seconds,
        )

    def fetch_reviews(
        self,
        product_url: str,
        platform: str,
        product_id: str | None,
        product_name: str = "",
    ) -> ProviderReviewResult:
        res = self._last_adapter_cache.get(product_url)
        if res is None:
            res = self._run_adapter(product_url, platform)

        if res.status == RetrievalStatus.SUCCESS and res.reviews:
            return ProviderReviewResult(
                status=RetrievalStatus.SUCCESS,
                provider_name=self.provider_name,
                source_type=res.source_type or "public_json_ld",
                source_detail=res.source_detail or f"{platform} Public Structured Metadata",
                reviews=res.reviews,
                product_name=res.product_name or product_name,
                product_image_url=res.product_image_url,
                message=res.message,
                http_status=res.http_status,
            )

        return ProviderReviewResult(
            status=res.status,
            provider_name=self.provider_name,
            source_type=res.source_type or "public_web_check",
            source_detail=res.source_detail or f"{platform} Public Page Check",
            reviews=[],
            product_name=product_name or res.product_name,
            product_image_url=res.product_image_url,
            message=res.message,
            http_status=res.http_status,
            retry_after_seconds=res.retry_after_seconds,
        )
