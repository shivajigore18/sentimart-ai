"""Provider registry orchestrating product identification and review retrieval."""

from __future__ import annotations

from services.base_adapter import RetrievalStatus, normalize_product_url, validate_url
from services.providers.apify_provider import ApifyProvider
from services.providers.authorized_feed import AuthorizedFeedProvider
from services.providers.base import (
    UNVERIFIED_PRODUCT_NAME,
    BaseReviewProvider,
    ProductMetadata,
    ProviderReviewResult,
)
from services.providers.public_metadata import PublicMetadataProvider
from services.providers.rainforest_provider import RainforestProvider
from services.providers.rapidapi_provider import RapidApiProvider
from services.providers.serpapi_provider import SerpApiProvider
from services.review_processor import ADAPTER_REGISTRY


def get_registered_providers() -> list[BaseReviewProvider]:
    """Return ordered list of authorized providers followed by public metadata fallback."""
    return [
        AuthorizedFeedProvider(),
        SerpApiProvider(),
        RainforestProvider(),
        ApifyProvider(),
        RapidApiProvider(),
        PublicMetadataProvider(),
    ]


def list_provider_statuses() -> list[dict[str, str | bool]]:
    """Summarize provider support, configuration status, and pricing notes."""
    rows: list[dict[str, str | bool]] = []
    for provider in get_registered_providers():
        rows.append(
            {
                "provider": provider.provider_name,
                "platforms": ", ".join(provider.supported_platforms),
                "requires_api_key": provider.requires_api_key,
                "configured": provider.is_configured(),
                "pricing": provider.pricing_summary,
            }
        )
    return rows


def identify_product_metadata(
    raw_url: str,
    providers: list[BaseReviewProvider] | None = None,
) -> ProductMetadata:
    """
    Validate a submitted product URL, detect marketplace & product ID, and
    identify exact marketplace metadata without starting sentiment analysis.
    """
    normalized_url = normalize_product_url(raw_url)
    is_valid, platform, message = validate_url(normalized_url)
    if not is_valid or not platform:
        status = (
            RetrievalStatus.UNSUPPORTED_PLATFORM
            if "Unsupported website" in message
            else RetrievalStatus.INVALID_URL
        )
        return ProductMetadata(
            status=status,
            platform=platform or "Unknown",
            product_id=None,
            product_name=UNVERIFIED_PRODUCT_NAME,
            product_url=normalized_url,
            metadata_verified=False,
            source_provider="URL Validator",
            message=message,
        )

    adapter_cls = ADAPTER_REGISTRY.get(platform)
    product_id = adapter_cls().extract_product_id(normalized_url) if adapter_cls else None

    provider_list = providers if providers is not None else get_registered_providers()

    # 1. Try configured authorized providers first (skipping public fallback in pass 1)
    for provider in provider_list:
        if isinstance(provider, PublicMetadataProvider):
            continue
        if provider.supports_platform(platform) and provider.is_configured(platform):
            meta = provider.fetch_product_metadata(normalized_url, platform, product_id)
            if meta.metadata_verified:
                return meta

    # 2. Fall back to zero-cost PublicMetadataProvider
    public_provider = next(
        (p for p in provider_list if isinstance(p, PublicMetadataProvider)),
        PublicMetadataProvider(),
    )
    return public_provider.fetch_product_metadata(normalized_url, platform, product_id)


def retrieve_product_reviews(
    metadata: ProductMetadata,
    providers: list[BaseReviewProvider] | None = None,
) -> ProviderReviewResult:
    """
    Retrieve reviews for a user-confirmed product through configured authorized
    providers, falling back to public JSON-LD if available.
    """
    provider_list = providers if providers is not None else get_registered_providers()
    platform = metadata.platform
    last_failure: ProviderReviewResult | None = None

    for provider in provider_list:
        if not provider.supports_platform(platform):
            continue
        if not provider.is_configured(platform):
            continue

        result = provider.fetch_reviews(
            product_url=metadata.product_url,
            platform=platform,
            product_id=metadata.product_id,
            product_name="" if metadata.product_name == UNVERIFIED_PRODUCT_NAME else metadata.product_name,
        )
        if not result.platform:
            result.platform = platform
        if result.status == RetrievalStatus.SUCCESS and result.reviews:
            return result
        last_failure = result

    if last_failure is not None:
        return last_failure

    return ProviderReviewResult(
        status=RetrievalStatus.UNAVAILABLE,
        provider_name="No Provider Configured",
        source_type="no_provider",
        source_detail="No Review Provider Available",
        platform=platform,
        reviews=[],
        product_name=metadata.product_name,
        message=(
            f"No authorized review provider returned reviews for {platform}. "
            "Use CSV Upload, Manual Review Paste, or Demo Sample Data below."
        ),
    )
