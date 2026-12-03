"""Modular ReviewProvider package for authorized product metadata and review retrieval."""

from services.providers.base import (
    UNVERIFIED_PRODUCT_NAME,
    BaseReviewProvider,
    ProductMetadata,
    ProviderReviewResult,
)
from services.providers.registry import (
    get_registered_providers,
    identify_product_metadata,
    list_provider_statuses,
    retrieve_product_reviews,
)

__all__ = [
    "BaseReviewProvider",
    "ProductMetadata",
    "ProviderReviewResult",
    "UNVERIFIED_PRODUCT_NAME",
    "get_registered_providers",
    "identify_product_metadata",
    "list_provider_statuses",
    "retrieve_product_reviews",
]
