"""Optional RapidAPI provider supporting configured Amazon, Flipkart, and Meesho endpoints."""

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

_RAPID_ENV_BY_PLATFORM: dict[str, tuple[str, str]] = {
    "Amazon India": ("RAPIDAPI_AMAZON_URL", "RAPIDAPI_AMAZON_HOST"),
    "Flipkart": ("RAPIDAPI_FLIPKART_URL", "RAPIDAPI_FLIPKART_HOST"),
    "Meesho": ("RAPIDAPI_MEESHO_URL", "RAPIDAPI_MEESHO_HOST"),
}


class RapidApiProvider(BaseReviewProvider):
    """
    Optional RapidAPI Marketplace adapter.

    Pricing & free allowance vary by third-party publisher (~10-100 req/mo free,
    paid tiers typically ~$10-$20/mo).
    """

    provider_name = "RapidAPI Marketplace"
    supported_platforms = ("Amazon India", "Flipkart", "Meesho")
    requires_api_key = True
    pricing_summary = "Varies by API publisher (small free tier; paid plans ~$10-$20/mo)"

    def _endpoint_for(self, platform: str) -> tuple[str, str]:
        url_key, host_key = _RAPID_ENV_BY_PLATFORM.get(platform, ("", ""))
        return (
            get_config_value(url_key) if url_key else "",
            get_config_value(host_key) if host_key else "",
        )

    def is_configured(self, platform: str | None = None) -> bool:
        key = get_config_value("RAPIDAPI_KEY")
        if not key:
            return False
        if platform:
            url, host = self._endpoint_for(platform)
            return bool(url and host)
        return any(all(self._endpoint_for(p)) for p in self.supported_platforms)

    def _query(
        self, product_url: str, platform: str, product_id: str | None
    ) -> tuple[dict | None, int | None, int | None, str]:
        api_key = get_config_value("RAPIDAPI_KEY")
        endpoint_url, host = self._endpoint_for(platform)
        if not api_key or not endpoint_url or not host:
            return None, None, None, f"RapidAPI endpoint is not configured for {platform}."

        headers = {
            "x-rapidapi-key": api_key,
            "x-rapidapi-host": host,
            "Accept": "application/json",
        }
        try:
            resp = requests.get(
                endpoint_url,
                params={"url": product_url, "product_id": product_id or "", "asin": product_id or ""},
                headers=headers,
                timeout=settings.http_timeout_seconds,
            )
        except requests.Timeout:
            return None, None, None, f"RapidAPI request timed out for {platform}."
        except requests.RequestException as exc:
            return None, None, None, f"RapidAPI network error: {exc}"

        if resp.status_code != 200:
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            return None, resp.status_code, retry_after, f"RapidAPI returned HTTP {resp.status_code}."

        try:
            payload = resp.json()
        except ValueError:
            return None, 200, None, "RapidAPI did not return valid JSON."

        if not isinstance(payload, dict):
            return {"reviews": payload if isinstance(payload, list) else []}, 200, None, "OK"
        return payload, 200, None, "OK"

    def fetch_product_metadata(
        self, product_url: str, platform: str, product_id: str | None
    ) -> ProductMetadata:
        payload, status_code, retry_after, msg = self._query(product_url, platform, product_id)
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

        data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        title = str(
            data.get("product_name") or data.get("product_title") or data.get("title") or ""
        ).strip()
        image = str(data.get("product_photo") or data.get("image") or "").strip()
        return ProductMetadata(
            status=RetrievalStatus.SUCCESS,
            platform=platform,
            product_id=product_id,
            product_name=title or UNVERIFIED_PRODUCT_NAME,
            product_image_url=image if is_valid_http_url(image) else "",
            product_url=product_url,
            metadata_verified=bool(title),
            source_provider=self.provider_name,
            http_status=200,
            message=f"Identified product via RapidAPI ({platform}).",
        )

    def fetch_reviews(
        self,
        product_url: str,
        platform: str,
        product_id: str | None,
        product_name: str = "",
    ) -> ProviderReviewResult:
        payload, status_code, retry_after, msg = self._query(product_url, platform, product_id)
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
                source_detail=f"RapidAPI ({platform})",
                http_status=status_code,
                retry_after_seconds=retry_after,
                message=msg,
            )

        data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        resolved_name = str(
            data.get("product_name") or data.get("product_title") or product_name or f"{platform} Product"
        ).strip()
        raw_reviews = data.get("reviews") or payload.get("reviews") or []
        reviews = normalize_review_items(
            raw_reviews if isinstance(raw_reviews, list) else [],
            product_name=resolved_name,
            platform_name=platform,
            prefix="RAPI",
        )
        if not reviews:
            return ProviderReviewResult(
                status=RetrievalStatus.MISSING_REVIEWS,
                provider_name=self.provider_name,
                source_type="authorized_api",
                source_detail=f"RapidAPI ({platform})",
                product_name=resolved_name,
                http_status=200,
                message=f"RapidAPI returned zero reviews for this {platform} product.",
            )

        return ProviderReviewResult(
            status=RetrievalStatus.SUCCESS,
            provider_name=self.provider_name,
            source_type="authorized_api",
            source_detail=f"RapidAPI ({platform})",
            reviews=reviews,
            product_name=resolved_name,
            http_status=200,
            message=f"Retrieved {len(reviews)} reviews via RapidAPI ({platform}).",
        )
