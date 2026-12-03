"""Tests for URL validation, platform adapters, CSV parsing, and manual input."""

from __future__ import annotations

import io
from unittest.mock import Mock, patch

import pytest
import requests

from services.amazon import AmazonIndiaAdapter
from services.base_adapter import RetrievalStatus, detect_platform, validate_url
from services.flipkart import FlipkartAdapter
from services.meesho import MeeshoAdapter
from services.review_processor import (
    analyze_product_url,
    get_csv_template_bytes,
    list_sample_products,
    load_sample_reviews,
    parse_manual_reviews,
    parse_uploaded_csv,
)


def test_detect_platform_and_validate_url() -> None:
    assert detect_platform("https://www.amazon.in/dp/B09XS7JWHH") == "Amazon India"
    assert detect_platform("https://amzn.in/d/abc123") == "Amazon India"
    assert detect_platform("https://amzn.to/3xyz99") == "Amazon India"
    assert detect_platform("https://www.flipkart.com/noise-watch/p/itm123?pid=SMWXYZ") == "Flipkart"
    assert detect_platform("https://dl.flipkart.com/s/Z3bW11uuuN") == "Flipkart"
    assert detect_platform("dl.flipkart.com/s/Z3bW11uuuN") == "Flipkart"
    assert detect_platform("Take a look on Flipkart: https://dl.flipkart.com/s/Z3bW11uuuN") == "Flipkart"
    assert detect_platform("https://fkrt.it/abc123") == "Flipkart"
    assert detect_platform("https://www.meesho.com/cotton-kurti/p/5xyz9") == "Meesho"
    assert detect_platform("https://lt.meesho.com/abc12") == "Meesho"
    assert detect_platform("https://www.ebay.com/itm/123") is None

    ok, plat, _ = validate_url("https://www.amazon.in/dp/B09XS7JWHH")
    assert ok is True
    assert plat == "Amazon India"

    ok, plat, msg = validate_url("not-a-url")
    assert ok is False
    assert plat is None
    assert "Invalid URL" in msg

    ok, plat, msg = validate_url("https://www.example.com/item/1")
    assert ok is False
    assert plat is None
    assert "Unsupported website" in msg


def test_extract_product_ids() -> None:
    assert AmazonIndiaAdapter().extract_product_id("https://www.amazon.in/Some-Product/dp/B09XS7JWHH/ref=sr_1") == "B09XS7JWHH"
    assert FlipkartAdapter().extract_product_id("https://www.flipkart.com/watch/p/itm99ab?pid=SMW12345") == "SMW12345"
    assert FlipkartAdapter().extract_product_id("https://www.flipkart.com/watch/p/itm99ab") == "itm99ab"
    assert FlipkartAdapter().extract_product_id("https://dl.flipkart.com/s/Z3bW11uuuN") == "Z3bW11uuuN"
    assert MeeshoAdapter().extract_product_id("https://www.meesho.com/kurti/p/4k8m2") == "4k8m2"


def test_flipkart_short_link_redirect_and_captcha_handling() -> None:
    resp_captcha = Mock(
        status_code=200,
        url="https://www.flipkart.com/boat-airdopes-141/p/itm123?pid=ACCG123",
        text="<html>Please verify you are not a robot</html>",
        headers={},
    )
    with patch("services.base_adapter.requests.get", return_value=resp_captcha):
        result = analyze_product_url("https://dl.flipkart.com/s/Z3bW11uuuN")
    assert result.status == RetrievalStatus.RESTRICTED_ACCESS
    assert result.platform == "Flipkart"
    assert result.product_id == "ACCG123"
    assert result.product_name == "Boat Airdopes 141"

    resp_direct_captcha = Mock(
        status_code=200,
        url="https://dl.flipkart.com/s/Z3bW11uuuN",
        text="<html>captcha</html>",
        headers={},
    )
    with patch("services.base_adapter.requests.get", return_value=resp_direct_captcha):
        result2 = analyze_product_url("https://dl.flipkart.com/s/Z3bW11uuuN")
    assert result2.product_id == "Z3bW11uuuN"
    assert result2.product_name == "Flipkart Product (Z3bW11uuuN)"


def test_url_adapter_handles_restricted_404_and_network_errors() -> None:
    resp_403 = Mock(status_code=403, text="Forbidden")
    with patch("services.base_adapter.requests.get", return_value=resp_403):
        result = analyze_product_url("https://www.amazon.in/dp/B09XS7JWHH")
    assert result.status == RetrievalStatus.RESTRICTED_ACCESS
    assert result.http_status == 403

    resp_captcha = Mock(status_code=200, text="<html>Enter the characters you see below</html>")
    with patch("services.base_adapter.requests.get", return_value=resp_captcha):
        result = analyze_product_url("https://www.amazon.in/dp/B09XS7JWHH")
    assert result.status == RetrievalStatus.RESTRICTED_ACCESS

    resp_404 = Mock(status_code=404, text="Not Found")
    with patch("services.base_adapter.requests.get", return_value=resp_404):
        result = analyze_product_url("https://www.flipkart.com/item/p/itm123")
    assert result.status == RetrievalStatus.UNAVAILABLE

    with patch("services.base_adapter.requests.get", side_effect=requests.Timeout("timed out")):
        result = analyze_product_url("https://www.meesho.com/kurti/p/5xyz9")
    assert result.status == RetrievalStatus.NETWORK_ERROR


def test_url_adapter_extracts_public_json_ld_when_present() -> None:
    html = """
    <html>
      <head>
        <title>Test Headphones</title>
        <script type="application/ld+json">
        {
          "@type": "Product",
          "name": "Test Headphones",
          "review": [
            {"name": "Nice", "reviewBody": "Very clear sound", "reviewRating": {"ratingValue": "5"}, "datePublished": "2026-09-01"}
          ]
        }
        </script>
      </head>
    </html>
    """
    resp_ok = Mock(status_code=200, text=html)
    with patch("services.base_adapter.requests.get", return_value=resp_ok):
        result = analyze_product_url("https://www.amazon.in/dp/B09XS7JWHH")
    assert result.status == RetrievalStatus.SUCCESS
    assert len(result.reviews) == 1
    assert result.reviews[0].rating == 5.0


def test_flipkart_http_429_respects_retry_after_and_does_not_retry() -> None:
    resp_429 = Mock(status_code=429, text="Too Many Requests", headers={"Retry-After": "45"})
    with patch("services.base_adapter.requests.get", return_value=resp_429) as mock_get:
        result = analyze_product_url(
            "https://www.flipkart.com/noise-colorfit-pro-5/p/itm123?pid=SMWXYZ"
        )
    assert mock_get.call_count == 1
    assert result.status == RetrievalStatus.RESTRICTED_ACCESS
    assert result.platform == "Flipkart"
    assert result.http_status == 429
    assert result.retry_after_seconds == 45
    assert "429" in result.message
    assert "Noise Colorfit Pro 5" in result.product_name


def test_flipkart_timeout_and_permitted_success_paths() -> None:
    with patch("services.base_adapter.requests.get", side_effect=requests.Timeout("timed out")):
        timeout_res = analyze_product_url(
            "https://www.flipkart.com/noise-watch/p/itm123?pid=SMW999"
        )
    assert timeout_res.status == RetrievalStatus.NETWORK_ERROR
    assert timeout_res.platform == "Flipkart"
    assert timeout_res.product_id == "SMW999"

    html = """
    <html><head><title>Noise Watch</title>
      <script type="application/ld+json">
      {"@type": "Product", "name": "Noise Watch Pro",
       "review": [{"name": "Solid", "reviewBody": "Great AMOLED display", "reviewRating": {"ratingValue": "5"}}]}
      </script>
    </head></html>
    """
    resp_502 = Mock(status_code=502, text="Bad Gateway", headers={})
    resp_ok = Mock(status_code=200, text=html, headers={})
    with patch("services.base_adapter.requests.get", side_effect=[resp_502, resp_ok]) as mock_get:
        with patch("services.base_adapter.time.sleep"):
            ok_res = analyze_product_url("https://www.flipkart.com/noise-watch/p/itm123")
    assert mock_get.call_count == 2
    assert ok_res.status == RetrievalStatus.SUCCESS
    assert ok_res.product_name == "Noise Watch Pro"
    assert len(ok_res.reviews) == 1


def test_parse_uploaded_csv_and_missing_column_error() -> None:
    csv_bytes = io.BytesIO(
        b"title,comment,stars,date\n"
        b"Good,Works great for study,5,2026-10-01\n"
        b"Bad,Stopped working,,invalid-date\n"
        b",,,\n"
    )
    reviews, meta = parse_uploaded_csv(
        csv_bytes, default_product_name="USB Mic", default_platform="Flipkart"
    )
    assert meta["source_type"] == "csv_upload"
    assert len(reviews) == 2
    assert reviews[0].rating == 5.0
    assert reviews[0].review_date == "2026-10-01"
    assert reviews[0].platform_name == "Flipkart"
    assert reviews[1].rating is None
    assert reviews[1].review_date is None

    alt_csv = io.BytesIO(
        "review_heading,review_body,overall_rating,review_time\n"
        "Superb,Battery lasts 5 days - café awesome!,4,2026-10-12\n".encode("latin-1")
    )
    alt_reviews, _ = parse_uploaded_csv(
        alt_csv, default_product_name="Flipkart Watch", default_platform="Flipkart"
    )
    assert len(alt_reviews) == 1
    assert alt_reviews[0].review_title == "Superb"
    assert alt_reviews[0].rating == 4.0
    assert alt_reviews[0].platform_name == "Flipkart"

    bad_csv = io.BytesIO(b"foo,bar\n1,2\n")
    with pytest.raises(ValueError):
        parse_uploaded_csv(bad_csv)


def test_parse_manual_reviews() -> None:
    text = "[5] Great sound and battery life!\n---\n2★ | Mic is weak during calls."
    reviews = parse_manual_reviews(text, product_name="Buds Pro", platform_name="Flipkart")
    assert len(reviews) == 2
    assert reviews[0].rating == 5.0
    assert reviews[1].rating == 2.0
    assert reviews[0].product_name == "Buds Pro"
    assert reviews[0].platform_name == "Flipkart"


def test_sample_dataset_and_template() -> None:
    products = list_sample_products()
    assert len(products) >= 3
    reviews = load_sample_reviews("SoundCore Q20i Wireless Headphones")
    assert len(reviews) == 10
    template_bytes = get_csv_template_bytes()
    header_line = template_bytes.decode("utf-8").splitlines()[0]
    assert header_line == "review_title,review_text,rating,review_date"
    parsed_tpl, _ = parse_uploaded_csv(
        io.BytesIO(template_bytes),
        default_product_name="Template Watch",
        default_platform="Flipkart",
    )
    assert len(parsed_tpl) == 2
    assert parsed_tpl[0].platform_name == "Flipkart"
