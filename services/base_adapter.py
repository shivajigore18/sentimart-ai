"""Base platform adapter, URL validation, and permitted metadata retrieval."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from config.settings import settings

TRANSIENT_HTTP_STATUSES = {500, 502, 504}


class RetrievalStatus(str, Enum):
    """Outcome states for platform URL validation and retrieval."""

    SUCCESS = "success"
    PUBLIC_METADATA_ONLY = "public_metadata_only"
    RESTRICTED_ACCESS = "restricted_access"
    UNAVAILABLE = "unavailable"
    MISSING_REVIEWS = "missing_reviews"
    INVALID_URL = "invalid_url"
    UNSUPPORTED_PLATFORM = "unsupported_platform"
    NETWORK_ERROR = "network_error"


@dataclass
class RawReview:
    """Standardized raw review payload prior to NLP preprocessing."""

    review_id: str | None = None
    review_title: str = ""
    review_description: str = ""
    rating: float | None = None
    review_date: str | None = None
    product_name: str = ""
    platform_name: str = ""


@dataclass
class AdapterResult:
    """Structured response returned by every platform adapter."""

    status: RetrievalStatus
    platform: str
    product_id: str | None = None
    product_name: str = ""
    product_image_url: str = ""
    metadata_verified: bool = False
    product_url: str = ""
    source_type: str = ""
    source_detail: str = ""
    reviews: list[RawReview] = field(default_factory=list)
    message: str = ""
    http_status: int | None = None
    retry_after_seconds: int | None = None


ANTI_BOT_MARKERS = (
    "captcha",
    "enter the characters you see below",
    "sorry, we just need to make sure you're not a robot",
    "robot check",
    "cf-browser-verification",
    "challenge-platform",
    "attention required! | cloudflare",
    "access denied",
    "are you a human",
    "verify you are human",
    "recaptcha",
)


def parse_retry_after(header_value: str | None) -> int | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into non-negative seconds."""
    if not header_value:
        return None
    cleaned = str(header_value).strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return max(0, int(cleaned))
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0, int(round(delta)))
    except (TypeError, ValueError):
        return None


def normalize_product_url(raw_input: str) -> str:
    """
    Extract and normalize a product URL from user input.

    Supports raw URLs, mobile share-sheet text containing an embedded URL, and
    scheme-less supported domains (e.g. 'dl.flipkart.com/s/...').
    """
    text = (raw_input or "").strip()
    if not text:
        return ""

    http_match = re.search(r"https?://[^\s<>\"']+", text, re.I)
    if http_match:
        return http_match.group(0).rstrip(".,);")

    domain_match = re.search(
        r"\b(?:[a-z0-9-]+\.)*(?:amazon\.in|amzn\.in|amzn\.to|flipkart\.com|fkrt\.it|fkrt\.co|meesho\.com)[^\s<>\"']*",
        text,
        re.I,
    )
    if domain_match:
        return "https://" + domain_match.group(0).rstrip(".,);")

    return text


def is_valid_http_url(url: str) -> bool:
    """Return True if the string is a well-formed HTTP or HTTPS URL."""
    if not url or not isinstance(url, str):
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc) and "." in parsed.netloc


def detect_platform(url: str) -> str | None:
    """Identify supported Indian e-commerce platform from URL hostname."""
    normalized = normalize_product_url(url)
    if not is_valid_http_url(normalized):
        return None
    host = urlparse(normalized).netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]

    if host in {"amazon.in", "amzn.in", "amzn.to", "m.amazon.in"} or host.endswith(
        ".amazon.in"
    ):
        return "Amazon India"
    if host in {
        "flipkart.com",
        "dl.flipkart.com",
        "m.flipkart.com",
        "fkrt.it",
        "fkrt.co",
    } or host.endswith(".flipkart.com"):
        return "Flipkart"
    if host in {
        "meesho.com",
        "m.meesho.com",
        "lt.meesho.com",
        "app.meesho.com",
    } or host.endswith(".meesho.com"):
        return "Meesho"
    return None


def validate_url(url: str) -> tuple[bool, str | None, str]:
    """Validate URL format and check whether it belongs to a supported platform."""
    cleaned = normalize_product_url(url)
    if not cleaned:
        return False, None, "Please enter a product URL."
    if not is_valid_http_url(cleaned):
        return (
            False,
            None,
            "Invalid URL format. Include https:// and a valid domain name.",
        )
    platform = detect_platform(cleaned)
    if platform is None:
        return (
            False,
            None,
            "Unsupported website. Supported platforms are Amazon India, Flipkart, and Meesho.",
        )
    return True, platform, f"Detected platform: {platform}"


class BasePlatformAdapter(ABC):
    """Abstract adapter for platform-specific URL parsing and permitted data retrieval."""

    platform_name: str = ""
    extra_anti_bot_markers: tuple[str, ...] = ()

    @abstractmethod
    def extract_product_id(self, url: str) -> str | None:
        """Extract platform product identifier (e.g., ASIN, PID, or slug ID)."""

    def has_authorized_api_configured(self) -> bool:
        """Return True if an authorized API/feed is configured in environment settings."""
        return bool(settings.authorized_review_feed_url)

    def _http_get_with_transient_retry(
        self,
        url: str,
        headers: dict[str, str],
        params: dict[str, str] | None = None,
    ) -> requests.Response:
        """
        Execute a polite HTTP GET with bounded timeout.

        Retries only on transient 500/502/504 errors up to `http_max_transient_retries`.
        Never retries HTTP 429, 401, 403, 404, or 503 rate-limit/anti-bot responses.
        """
        max_retries = settings.http_max_transient_retries
        attempt = 0
        while True:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=settings.http_timeout_seconds,
                allow_redirects=True,
            )
            if response.status_code in TRANSIENT_HTTP_STATUSES and attempt < max_retries:
                attempt += 1
                time.sleep(0.5)
                continue
            return response

    def enrich_permitted_metadata(
        self, product_url: str, product_id: str | None
    ) -> str | None:
        """Optional hook for platform-specific official metadata APIs (never reviews)."""
        return None

    def fetch_from_authorized_feed(
        self, product_url: str, product_id: str | None
    ) -> AdapterResult | None:
        """Query a user-configured authorized JSON review endpoint if available."""
        feed_url = settings.authorized_review_feed_url.strip()
        if not feed_url:
            return None

        headers = {"Accept": "application/json"}
        if settings.authorized_review_feed_token:
            headers["Authorization"] = f"Bearer {settings.authorized_review_feed_token}"

        try:
            resp = self._http_get_with_transient_retry(
                feed_url,
                headers=headers,
                params={
                    "platform": self.platform_name,
                    "product_id": product_id or "",
                    "product_url": product_url,
                },
            )
        except requests.Timeout:
            return AdapterResult(
                status=RetrievalStatus.NETWORK_ERROR,
                platform=self.platform_name,
                product_id=product_id,
                product_url=product_url,
                source_type="authorized_api",
                source_detail="Configured Authorized Review Feed",
                message="Authorized review feed timed out.",
            )
        except requests.RequestException as exc:
            return AdapterResult(
                status=RetrievalStatus.NETWORK_ERROR,
                platform=self.platform_name,
                product_id=product_id,
                product_url=product_url,
                source_type="authorized_api",
                source_detail="Configured Authorized Review Feed",
                message=f"Authorized feed request failed: {exc}",
            )

        if resp.status_code != 200:
            retry_after = parse_retry_after(
                getattr(resp, "headers", {}).get("Retry-After")
            )
            is_restricted = resp.status_code in {401, 403, 429}
            return AdapterResult(
                status=RetrievalStatus.RESTRICTED_ACCESS
                if is_restricted
                else RetrievalStatus.UNAVAILABLE,
                platform=self.platform_name,
                product_id=product_id,
                product_url=product_url,
                source_type="authorized_api",
                source_detail="Configured Authorized Review Feed",
                http_status=resp.status_code,
                retry_after_seconds=retry_after,
                message=f"Authorized feed returned HTTP {resp.status_code}.",
            )

        try:
            payload = resp.json()
        except ValueError:
            return AdapterResult(
                status=RetrievalStatus.UNAVAILABLE,
                platform=self.platform_name,
                product_id=product_id,
                product_url=product_url,
                source_type="authorized_api",
                source_detail="Configured Authorized Review Feed",
                message="Authorized feed did not return valid JSON.",
            )

        product_name = str(payload.get("product_name") or f"{self.platform_name} Product")
        raw_items = payload.get("reviews") or []
        reviews = self._normalize_feed_reviews(raw_items, product_name)
        if not reviews:
            return AdapterResult(
                status=RetrievalStatus.MISSING_REVIEWS,
                platform=self.platform_name,
                product_id=product_id,
                product_name=product_name,
                product_url=product_url,
                source_type="authorized_api",
                source_detail="Configured Authorized Review Feed",
                message="Authorized feed responded but returned zero reviews for this product.",
            )

        return AdapterResult(
            status=RetrievalStatus.SUCCESS,
            platform=self.platform_name,
            product_id=product_id,
            product_name=product_name,
            product_url=product_url,
            source_type="authorized_api",
            source_detail="Configured Authorized Review Feed",
            reviews=reviews,
            http_status=200,
            message=f"Retrieved {len(reviews)} reviews from authorized feed.",
        )

    def _normalize_feed_reviews(
        self, raw_items: list[dict[str, Any]], product_name: str
    ) -> list[RawReview]:
        """Convert JSON feed entries into RawReview objects."""
        reviews: list[RawReview] = []
        for idx, item in enumerate(raw_items, start=1):
            desc = str(item.get("review_description") or item.get("text") or "").strip()
            title = str(item.get("review_title") or item.get("title") or "").strip()
            if not desc and not title:
                continue
            rating_val = item.get("rating")
            try:
                rating = float(rating_val) if rating_val not in (None, "") else None
            except (TypeError, ValueError):
                rating = None
            reviews.append(
                RawReview(
                    review_id=str(item.get("review_id") or f"API-{idx}"),
                    review_title=title,
                    review_description=desc,
                    rating=rating,
                    review_date=str(item.get("review_date") or item.get("date") or "") or None,
                    product_name=str(item.get("product_name") or product_name),
                    platform_name=self.platform_name,
                )
            )
        return reviews

    def fetch_public_metadata_and_reviews(self, url: str) -> AdapterResult:
        """
        Perform a polite HTTP check for publicly exposed product metadata and
        structured JSON-LD reviews without bypassing CAPTCHAs, rate limits, or
        anti-bot protections.
        """
        cleaned_url = normalize_product_url(url)
        product_id = self.extract_product_id(cleaned_url)
        inferred_name = self._infer_name_from_url(cleaned_url, product_id)

        # 1. Use authorized review feed first if configured
        feed_result = self.fetch_from_authorized_feed(cleaned_url, product_id)
        if feed_result is not None:
            return feed_result

        # 2. Check optional official metadata API (e.g., Flipkart Affiliate catalog API)
        api_product_name = self.enrich_permitted_metadata(cleaned_url, product_id)
        if api_product_name:
            inferred_name = api_product_name

        # 3. Polite HTTP GET without anti-bot evasion (never retries 429)
        headers = {
            "User-Agent": "SentimartAcademicProject/1.0 (+https://sentimart-ai.streamlit.app)",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-IN,en;q=0.9",
        }
        try:
            response = self._http_get_with_transient_retry(cleaned_url, headers=headers)
        except requests.Timeout:
            return AdapterResult(
                status=RetrievalStatus.NETWORK_ERROR,
                platform=self.platform_name,
                product_id=product_id,
                product_name=inferred_name,
                product_url=cleaned_url,
                source_type="public_web_check",
                source_detail=f"{self.platform_name} Public Page Check",
                message=(
                    f"Request to {self.platform_name} timed out after {settings.http_timeout_seconds}s. "
                    "Please upload a CSV or paste reviews manually."
                ),
            )
        except requests.RequestException as exc:
            return AdapterResult(
                status=RetrievalStatus.NETWORK_ERROR,
                platform=self.platform_name,
                product_id=product_id,
                product_name=inferred_name,
                product_url=cleaned_url,
                source_type="public_web_check",
                source_detail=f"{self.platform_name} Public Page Check",
                message=f"Network error contacting {self.platform_name}: {exc}",
            )

        # If a short URL redirected to a canonical product URL, extract richer metadata
        final_url = getattr(response, "url", None)
        if isinstance(final_url, str) and is_valid_http_url(final_url):
            resolved_id = self.extract_product_id(final_url)
            if resolved_id:
                product_id = resolved_id
            resolved_name = self._infer_name_from_url(final_url, product_id)
            if resolved_name and not resolved_name.startswith(f"{self.platform_name} Product"):
                inferred_name = resolved_name

        if response.status_code in {404, 410}:
            return AdapterResult(
                status=RetrievalStatus.UNAVAILABLE,
                platform=self.platform_name,
                product_id=product_id,
                product_name=inferred_name,
                product_url=cleaned_url,
                source_type="public_web_check",
                source_detail=f"{self.platform_name} Public Page Check",
                http_status=response.status_code,
                message=f"Product page on {self.platform_name} is unavailable (HTTP {response.status_code}).",
            )

        if response.status_code == 429:
            retry_after = parse_retry_after(
                getattr(response, "headers", {}).get("Retry-After")
            )
            wait_note = (
                f" Server requested Retry-After: {retry_after}s."
                if retry_after is not None
                else ""
            )
            return AdapterResult(
                status=RetrievalStatus.RESTRICTED_ACCESS,
                platform=self.platform_name,
                product_id=product_id,
                product_name=inferred_name,
                product_url=cleaned_url,
                source_type="public_web_check",
                source_detail=f"{self.platform_name} Public Page Check",
                http_status=429,
                retry_after_seconds=retry_after,
                message=(
                    f"Identified product '{inferred_name}' on {self.platform_name}, but "
                    f"{self.platform_name} rate-limited automated review retrieval (HTTP 429).{wait_note} "
                    "Rate limits and anti-bot controls are respected and never bypassed. "
                    "Supply reviews via CSV Upload or Manual Paste below to complete sentiment analysis."
                ),
            )

        if response.status_code in {401, 403, 503}:
            retry_after = parse_retry_after(
                getattr(response, "headers", {}).get("Retry-After")
            )
            return AdapterResult(
                status=RetrievalStatus.RESTRICTED_ACCESS,
                platform=self.platform_name,
                product_id=product_id,
                product_name=inferred_name,
                product_url=cleaned_url,
                source_type="public_web_check",
                source_detail=f"{self.platform_name} Public Page Check",
                http_status=response.status_code,
                retry_after_seconds=retry_after,
                message=(
                    f"Identified product '{inferred_name}' on {self.platform_name}, but "
                    f"{self.platform_name} restricted automated access (HTTP {response.status_code}). "
                    "Anti-bot protections are never bypassed. Supply reviews via CSV Upload or Manual Paste below."
                ),
            )

        if response.status_code >= 500:
            return AdapterResult(
                status=RetrievalStatus.UNAVAILABLE,
                platform=self.platform_name,
                product_id=product_id,
                product_name=inferred_name,
                product_url=cleaned_url,
                source_type="public_web_check",
                source_detail=f"{self.platform_name} Public Page Check",
                http_status=response.status_code,
                message=(
                    f"Identified product '{inferred_name}' on {self.platform_name}, but "
                    f"{self.platform_name} returned a temporary server error (HTTP {response.status_code}). "
                    "Please upload a CSV or paste reviews manually."
                ),
            )

        html_text = response.text or ""
        lower_html = html_text.lower()
        markers = ANTI_BOT_MARKERS + self.extra_anti_bot_markers
        if any(marker in lower_html for marker in markers):
            return AdapterResult(
                status=RetrievalStatus.RESTRICTED_ACCESS,
                platform=self.platform_name,
                product_id=product_id,
                product_name=inferred_name,
                product_url=cleaned_url,
                source_type="public_web_check",
                source_detail=f"{self.platform_name} Public Page Check",
                http_status=response.status_code,
                message=(
                    f"Identified product '{inferred_name}' on {self.platform_name}, but "
                    f"{self.platform_name} presented a CAPTCHA or bot-verification gate so live reviews could not be retrieved. "
                    "Use CSV Upload or Manual Review Paste below to complete sentiment analysis."
                ),
            )

        soup = BeautifulSoup(html_text, "html.parser")
        product_name, product_image_url, jsonld_reviews = self._parse_public_schema(soup)
        metadata_verified = bool(product_name)
        if not product_name:
            product_name = inferred_name

        if jsonld_reviews:
            return AdapterResult(
                status=RetrievalStatus.SUCCESS,
                platform=self.platform_name,
                product_id=product_id,
                product_name=product_name,
                product_image_url=product_image_url,
                metadata_verified=metadata_verified,
                product_url=cleaned_url,
                source_type="public_json_ld",
                source_detail=f"{self.platform_name} Public Structured Metadata",
                reviews=jsonld_reviews,
                http_status=response.status_code,
                message=f"Retrieved {len(jsonld_reviews)} publicly embedded structured reviews.",
            )

        return AdapterResult(
            status=RetrievalStatus.PUBLIC_METADATA_ONLY,
            platform=self.platform_name,
            product_id=product_id,
            product_name=product_name,
            product_image_url=product_image_url,
            metadata_verified=metadata_verified,
            product_url=cleaned_url,
            source_type="public_metadata_only",
            source_detail=f"{self.platform_name} Public Metadata Only",
            http_status=response.status_code,
            message=(
                f"Detected product '{product_name}' on {self.platform_name}, "
                "but full customer reviews are not exposed via an unrestricted public API. "
                "Please upload a CSV or paste reviews to run sentiment analysis."
            ),
        )

    @staticmethod
    def _is_generic_or_error_title(title: str) -> bool:
        """Return True if an HTML title looks like a generic site/CAPTCHA/error title."""
        low = (title or "").strip().lower()
        if len(low) < 4:
            return True
        generic = (
            "amazon.in",
            "flipkart.com",
            "meesho",
            "online shopping",
            "robot check",
            "captcha",
            "access denied",
            "attention required",
            "just a moment",
            "something went wrong",
            "404",
        )
        return any(low == g or (len(low) < 35 and g in low) for g in generic)

    def _parse_public_schema(
        self, soup: BeautifulSoup
    ) -> tuple[str, str, list[RawReview]]:
        """Extract verified product title, image URL, and any embedded JSON-LD reviews."""
        product_name = ""
        product_image_url = ""

        og_title = soup.find("meta", attrs={"property": "og:title"})
        if og_title and og_title.get("content"):
            candidate = str(og_title["content"]).strip()
            if not self._is_generic_or_error_title(candidate):
                product_name = candidate
        if not product_name and soup.title and soup.title.string:
            candidate = soup.title.string.strip()
            if not self._is_generic_or_error_title(candidate):
                product_name = candidate

        og_image = soup.find("meta", attrs={"property": "og:image"})
        if og_image and og_image.get("content"):
            img_candidate = str(og_image["content"]).strip()
            if is_valid_http_url(img_candidate):
                product_image_url = img_candidate

        extracted_reviews: list[RawReview] = []
        for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
            raw_json = script.string or script.get_text()
            if not raw_json:
                continue
            try:
                data = json.loads(raw_json)
            except ValueError:
                continue

            nodes = data if isinstance(data, list) else [data]
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                if node.get("@type") == "Product":
                    if node.get("name"):
                        candidate = str(node["name"]).strip()
                        if not self._is_generic_or_error_title(candidate):
                            product_name = candidate
                    img_field = node.get("image")
                    if not product_image_url and img_field:
                        img_candidate = (
                            str(img_field[0]).strip()
                            if isinstance(img_field, list) and img_field
                            else str(img_field).strip()
                        )
                        if is_valid_http_url(img_candidate):
                            product_image_url = img_candidate
                    rev_block = node.get("review") or []
                    if isinstance(rev_block, dict):
                        rev_block = [rev_block]
                    for idx, rev in enumerate(rev_block, start=1):
                        if not isinstance(rev, dict):
                            continue
                        body = str(rev.get("reviewBody") or "").strip()
                        headline = str(rev.get("name") or "").strip()
                        if not body and not headline:
                            continue
                        rating_val = None
                        rev_rating = rev.get("reviewRating")
                        if isinstance(rev_rating, dict):
                            try:
                                rating_val = float(rev_rating.get("ratingValue"))
                            except (TypeError, ValueError):
                                rating_val = None
                        extracted_reviews.append(
                            RawReview(
                                review_id=f"LD-{idx}",
                                review_title=headline,
                                review_description=body,
                                rating=rating_val,
                                review_date=str(rev.get("datePublished") or "") or None,
                                product_name=product_name,
                                platform_name=self.platform_name,
                            )
                        )
        return product_name, product_image_url, extracted_reviews

    def _infer_name_from_url(self, url: str, product_id: str | None) -> str:
        """Build a readable fallback product name from the URL slug, skipping short codes."""
        ignored_segments = {"dp", "gp", "product", "p", "dl", "s", "d", "product-reviews"}
        path_parts = [p for p in urlparse(url).path.split("/") if p]
        for part in path_parts:
            low = part.lower()
            if low in ignored_segments:
                continue
            if re.fullmatch(r"[A-Z0-9]{10}", part, re.I):
                continue
            if re.fullmatch(r"itm[a-z0-9]+", part, re.I):
                continue
            # Skip opaque short-link tokens like Z3bW11uuuN (no hyphen/underscore and mixed digits/case)
            if "-" not in part and "_" not in part and (
                any(ch.isdigit() for ch in part) or len(part) <= 12
            ):
                continue
            readable = re.sub(r"[-_]+", " ", part).strip()
            if len(readable) >= 4:
                return readable[:80].title()
        if product_id:
            return f"{self.platform_name} Product ({product_id})"
        return f"{self.platform_name} Product"
