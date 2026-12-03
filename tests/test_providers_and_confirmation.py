"""Tests for ReviewProvider plugins, Product Identification, and Product Confirmation flow."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from streamlit.testing.v1 import AppTest

from database.db import get_analysis_bundle, init_db
from models.sentiment_model import SentimentAnalyzer
from services.base_adapter import RetrievalStatus
from services.providers.apify_provider import ApifyProvider
from services.providers.authorized_feed import AuthorizedFeedProvider
from services.providers.base import UNVERIFIED_PRODUCT_NAME, ProductMetadata
from services.providers.rainforest_provider import RainforestProvider
from services.providers.rapidapi_provider import RapidApiProvider
from services.providers.registry import (
    identify_product_metadata,
    list_provider_statuses,
    retrieve_product_reviews,
)
from services.providers.serpapi_provider import SerpApiProvider


def test_provider_statuses_default_free_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "AUTHORIZED_REVIEW_FEED_URL",
        "SERPAPI_API_KEY",
        "RAINFOREST_API_KEY",
        "APIFY_API_TOKEN",
        "RAPIDAPI_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    statuses = list_provider_statuses()
    names = {s["provider"] for s in statuses}
    assert "SerpApi (Amazon India)" in names
    assert "Rainforest API (Amazon India)" in names
    assert "Apify Store Actor" in names
    assert "RapidAPI Marketplace" in names
    assert "Public Marketplace Metadata" in names
    public_row = next(s for s in statuses if s["provider"] == "Public Marketplace Metadata")
    assert public_row["configured"] is True


def test_serpapi_and_rainforest_amazon_providers_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERPAPI_API_KEY", "test-serp-key")
    serp = SerpApiProvider()
    assert serp.is_configured("Amazon India") is True
    assert serp.is_configured("Flipkart") is False

    serp_resp = Mock(
        status_code=200,
        headers={},
        json=lambda: {
            "product_results": {
                "title": "Sony WH-1000XM5 Wireless Headphones",
                "main_image": "https://m.media-amazon.com/images/I/test.jpg",
            },
            "reviews_information": {
                "reviews": [
                    {"id": "S1", "title": "Superb ANC", "text": "Best headphones!", "rating": 5, "date": "2026-10-01"}
                ]
            },
        },
    )
    with patch("services.providers.serpapi_provider.requests.get", return_value=serp_resp):
        meta = serp.fetch_product_metadata("https://www.amazon.in/dp/B09XS7JWHH", "Amazon India", "B09XS7JWHH")
        rev_res = serp.fetch_reviews("https://www.amazon.in/dp/B09XS7JWHH", "Amazon India", "B09XS7JWHH")
    assert meta.metadata_verified is True
    assert meta.product_name == "Sony WH-1000XM5 Wireless Headphones"
    assert meta.product_image_url == "https://m.media-amazon.com/images/I/test.jpg"
    assert rev_res.status == RetrievalStatus.SUCCESS
    assert len(rev_res.reviews) == 1

    # Failure handling (HTTP 429)
    with patch(
        "services.providers.serpapi_provider.requests.get",
        return_value=Mock(status_code=429, headers={"Retry-After": "12"}),
    ):
        err_res = serp.fetch_reviews("https://www.amazon.in/dp/B09XS7JWHH", "Amazon India", "B09XS7JWHH")
    assert err_res.status == RetrievalStatus.RESTRICTED_ACCESS
    assert err_res.retry_after_seconds == 12

    # Rainforest provider
    monkeypatch.setenv("RAINFOREST_API_KEY", "test-rf-key")
    rf = RainforestProvider()
    assert rf.is_configured("Amazon India") is True
    rf_prod_resp = Mock(
        status_code=200,
        headers={},
        json=lambda: {
            "product": {
                "title": "Sony WH-1000XM5",
                "main_image": {"link": "https://m.media-amazon.com/images/I/rf.jpg"},
            }
        },
    )
    rf_rev_resp = Mock(
        status_code=200,
        headers={},
        json=lambda: {
            "product": {"title": "Sony WH-1000XM5"},
            "reviews": [
                {"id": "R1", "title": "Great", "body": "Clear sound and bass", "rating": 5, "date": {"utc": "2026-10-02"}}
            ],
        },
    )
    with patch("services.providers.rainforest_provider.requests.get", side_effect=[rf_prod_resp, rf_rev_resp]):
        rf_meta = rf.fetch_product_metadata("https://www.amazon.in/dp/B09XS7JWHH", "Amazon India", "B09XS7JWHH")
        rf_revs = rf.fetch_reviews("https://www.amazon.in/dp/B09XS7JWHH", "Amazon India", "B09XS7JWHH")
    assert rf_meta.metadata_verified is True
    assert rf_revs.status == RetrievalStatus.SUCCESS
    assert len(rf_revs.reviews) == 1


def test_apify_rapidapi_and_authorized_feed_providers_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APIFY_API_TOKEN", "apify-tok")
    monkeypatch.setenv("APIFY_FLIPKART_ACTOR_ID", "actor~flipkart")
    apify = ApifyProvider()
    assert apify.is_configured("Flipkart") is True
    apify_resp = Mock(
        status_code=200,
        headers={},
        json=lambda: [
            {
                "product_name": "Noise ColorFit Pro 5",
                "image": "https://rukminim2.flixcart.com/image/watch.jpg",
                "title": "Good watch",
                "text": "Bright screen",
                "rating": 5,
            }
        ],
    )
    with patch("services.providers.apify_provider.requests.post", return_value=apify_resp):
        ap_revs = apify.fetch_reviews("https://www.flipkart.com/watch/p/itm1", "Flipkart", "itm1")
    assert ap_revs.status == RetrievalStatus.SUCCESS
    assert len(ap_revs.reviews) == 1

    monkeypatch.setenv("RAPIDAPI_KEY", "rapid-key")
    monkeypatch.setenv("RAPIDAPI_MEESHO_URL", "https://example.p.rapidapi.com/meesho")
    monkeypatch.setenv("RAPIDAPI_MEESHO_HOST", "example.p.rapidapi.com")
    rapid = RapidApiProvider()
    assert rapid.is_configured("Meesho") is True
    rapid_resp = Mock(
        status_code=200,
        headers={},
        json=lambda: {
            "data": {
                "product_name": "Jaipur Cotton Kurti",
                "reviews": [{"title": "Nice", "text": "Soft fabric", "rating": 4}],
            }
        },
    )
    with patch("services.providers.rapidapi_provider.requests.get", return_value=rapid_resp):
        rp_revs = rapid.fetch_reviews("https://www.meesho.com/kurti/p/5xyz9", "Meesho", "5xyz9")
    assert rp_revs.status == RetrievalStatus.SUCCESS
    assert len(rp_revs.reviews) == 1

    monkeypatch.setenv("AUTHORIZED_REVIEW_FEED_URL", "https://feed.example.com/reviews")
    feed = AuthorizedFeedProvider()
    assert feed.is_configured("Flipkart") is True
    feed_err = Mock(status_code=500, headers={})
    with patch("services.providers.authorized_feed.requests.get", return_value=feed_err):
        f_res = feed.fetch_reviews("https://www.flipkart.com/watch/p/itm1", "Flipkart", "itm1")
    assert f_res.status == RetrievalStatus.UNAVAILABLE


def test_identify_product_metadata_never_invents_name_on_captcha() -> None:
    resp_captcha = Mock(
        status_code=200,
        url="https://www.flipkart.com/google-pixel-11-obsidian-256-gb/p/itm1?pid=MOBHPHNV4FA6ZKGF",
        text="<html>Please verify you are not a robot</html>",
        headers={},
    )
    with patch("services.base_adapter.requests.get", return_value=resp_captcha):
        meta = identify_product_metadata("https://dl.flipkart.com/s/Z3bW11uuuN")

    assert meta.platform == "Flipkart"
    assert meta.product_id == "MOBHPHNV4FA6ZKGF"
    assert meta.metadata_verified is False
    assert meta.product_name == UNVERIFIED_PRODUCT_NAME
    assert "Z3bW11uuuN" not in meta.product_name
    assert meta.url_slug_hint == "Google Pixel 11 Obsidian 256 Gb"


def test_identify_product_metadata_extracts_verified_title_and_image() -> None:
    html = """
    <html>
      <head>
        <meta property="og:title" content="SoundCore Q20i Wireless Headphones" />
        <meta property="og:image" content="https://m.media-amazon.com/images/I/q20i.jpg" />
      </head>
      <body>Product page without reviews</body>
    </html>
    """
    resp_ok = Mock(status_code=200, url="https://www.amazon.in/dp/B09XS7JWHH", text=html, headers={})
    with patch("services.base_adapter.requests.get", return_value=resp_ok):
        meta = identify_product_metadata("https://www.amazon.in/dp/B09XS7JWHH")
    assert meta.metadata_verified is True
    assert meta.product_name == "SoundCore Q20i Wireless Headphones"
    assert meta.product_image_url == "https://m.media-amazon.com/images/I/q20i.jpg"
    assert meta.product_id == "B09XS7JWHH"


def test_product_confirmation_screen_confirm_auto_analysis_and_change_product(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'confirm_flow.db').as_posix()}"
    factory = init_db(db_url)
    analyzer = SentimentAnalyzer(allow_fallback=True)
    with patch.object(
        analyzer, "_load_transformer_weights", side_effect=OSError("offline test")
    ):
        analyzer.load()

    monkeypatch.setenv("SERPAPI_API_KEY", "test-serp-key")
    verified_meta = ProductMetadata(
        status=RetrievalStatus.PUBLIC_METADATA_ONLY,
        platform="Amazon India",
        product_id="B09XS7JWHH",
        product_name="SoundCore Q20i Wireless Headphones",
        product_image_url="https://m.media-amazon.com/images/I/q20i.jpg",
        product_url="https://www.amazon.in/dp/B09XS7JWHH",
        metadata_verified=True,
        source_provider="SerpApi (Amazon India)",
    )

    serp_rev_resp = Mock(
        status_code=200,
        headers={},
        json=lambda: {
            "product_results": {"title": "SoundCore Q20i Wireless Headphones"},
            "reviews_information": {
                "reviews": [
                    {"id": "S1", "title": "Great ANC", "text": "Awesome battery and sound!", "rating": 5, "date": "2026-10-01"},
                    {"id": "S2", "title": "Poor mic", "text": "Call clarity is disappointing.", "rating": 2, "date": "2026-10-02"},
                ]
            },
        },
    )

    script = """
import streamlit as st
from pages import confirm_product
from utils.ui_helpers import inject_custom_css
inject_custom_css()
confirm_product.render()
"""
    with (
        patch("database.db._SESSION_FACTORY", factory),
        patch("utils.import_ui.get_cached_analyzer", return_value=analyzer),
        patch("services.providers.serpapi_provider.requests.get", return_value=serp_rev_resp),
    ):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["pending_product_metadata"] = verified_meta
        at.run()
        assert not at.exception
        # Confirm Product must NOT run analysis until clicked
        assert "active_analysis_id" not in at.session_state

        # Click Confirm Product -> auto-retrieves via SerpApi and runs sentiment pipeline
        at.button(key="btn_confirm_product").click().run()
        assert not at.exception
        active_id = at.session_state["active_analysis_id"]
        assert active_id is not None

    bundle = get_analysis_bundle(int(active_id), session_factory=factory)
    assert bundle is not None
    summary, df = bundle
    assert summary["product_name"] == "SoundCore Q20i Wireless Headphones"
    assert summary["total_reviews"] == 2
    assert len(df) == 2

    # Test Change Product clears pending confirmation
    at_change = AppTest.from_string(script, default_timeout=60)
    at_change.session_state["pending_product_metadata"] = verified_meta
    at_change.session_state["pending_url"] = "https://www.amazon.in/dp/B09XS7JWHH"
    at_change.run()
    at_change.button(key="btn_change_product").click().run()
    assert not at_change.exception
    assert "pending_product_metadata" not in at_change.session_state
    assert at_change.session_state["pending_url"] == ""
