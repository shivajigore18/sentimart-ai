"""Smoke tests verifying all Streamlit pages, Black/Red theme, and fallback flows."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from database.db import get_analysis_bundle, init_db
from models.sentiment_model import SentimentAnalyzer
from pages import (
    about,
    analyze,
    comparison,
    confirm_product,
    dashboard,
    home,
    review_explorer,
)
from services.analysis import run_sentiment_pipeline
from services.base_adapter import AdapterResult, RetrievalStatus
from services.providers.base import (
    UNVERIFIED_PRODUCT_NAME,
    ProductMetadata,
    ProviderReviewResult,
)
from services.review_processor import parse_manual_reviews, parse_uploaded_csv

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_page_modules_import_cleanly() -> None:
    for mod in (
        home,
        analyze,
        confirm_product,
        dashboard,
        comparison,
        review_explorer,
        about,
    ):
        assert callable(mod.render)


def test_app_boots_with_black_red_theme_without_exceptions() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "Dark"


def test_dashboard_renders_cleanly_when_platform_access_restricted(tmp_path: Path) -> None:
    empty_db_url = f"sqlite:///{(tmp_path / 'empty_ui.db').as_posix()}"
    empty_factory = init_db(empty_db_url)
    restricted = AdapterResult(
        status=RetrievalStatus.RESTRICTED_ACCESS,
        platform="Flipkart",
        product_id="SMW123",
        product_name="Noise Colorfit",
        product_url="https://www.flipkart.com/noise-colorfit/p/itm1?pid=SMW123",
        http_status=429,
        retry_after_seconds=30,
        message="Flipkart rate-limited automated requests (HTTP 429).",
    )
    script = """
import streamlit as st
from pages import dashboard
from utils.ui_helpers import inject_custom_css
inject_custom_css()
dashboard.render()
"""
    with patch("database.db._SESSION_FACTORY", empty_factory):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["last_adapter_result"] = restricted
        at.run()
    assert not at.exception
    assert any("429" in w.value for w in at.warning)


def test_dashboard_renders_wordcloud_and_metrics_with_saved_reviews(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'populated_ui.db').as_posix()}"
    factory = init_db(db_url)
    analyzer = SentimentAnalyzer(allow_fallback=True)
    with patch.object(
        analyzer, "_load_transformer_weights", side_effect=OSError("offline test")
    ):
        analyzer.load()

    csv_payload = io.BytesIO(
        b"review_title,review_text,rating,review_date\n"
        b"Superb watch,Bright AMOLED display and long battery backup!,5,2026-10-01\n"
        b"Weak bluetooth,Bluetooth disconnects frequently and speaker is poor.,2,2026-10-05\n"
    )
    reviews, _ = parse_uploaded_csv(
        csv_payload, default_product_name="Noise Watch", default_platform="Flipkart"
    )
    out = run_sentiment_pipeline(
        raw_reviews=reviews,
        product_name="Noise Watch",
        platform_name="Flipkart",
        source_type="csv_upload",
        source_detail="CSV Upload (flipkart.csv)",
        analyzer=analyzer,
        persist=True,
        session_factory=factory,
    )

    script = """
from pages import dashboard
from utils.ui_helpers import inject_custom_css
inject_custom_css()
dashboard.render()
"""
    with patch("database.db._SESSION_FACTORY", factory):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["active_analysis_id"] = out.analysis_id
        at.session_state["last_adapter_result"] = ProviderReviewResult(
            status=RetrievalStatus.RESTRICTED_ACCESS,
            provider_name="Public Marketplace Metadata",
            source_type="public_web_check",
            source_detail="Flipkart Public Page Check",
            platform="Flipkart",
            message="Flipkart presented a CAPTCHA gate.",
        )
        at.run()
    assert not at.exception


def test_all_pages_render_under_black_red_theme(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'all_pages.db').as_posix()}"
    factory = init_db(db_url)
    analyzer = SentimentAnalyzer(allow_fallback=True)
    with patch.object(
        analyzer, "_load_transformer_weights", side_effect=OSError("offline test")
    ):
        analyzer.load()

    rev1 = parse_manual_reviews(
        "[5] Superb screen!\n---\n[2] Weak speaker.",
        product_name="Noise Watch",
        platform_name="Flipkart",
    )
    rev2 = parse_manual_reviews(
        "[4] Good comfort.\n---\n[1] Color faded fast.",
        product_name="Noise Watch",
        platform_name="Flipkart",
    )
    out1 = run_sentiment_pipeline(
        raw_reviews=rev1,
        product_name="Noise Watch",
        platform_name="Flipkart",
        source_type="manual_paste",
        source_detail="Manual Paste 1",
        analyzer=analyzer,
        persist=True,
        session_factory=factory,
    )
    run_sentiment_pipeline(
        raw_reviews=rev2,
        product_name="Noise Watch",
        platform_name="Flipkart",
        source_type="manual_paste",
        source_detail="Manual Paste 2",
        analyzer=analyzer,
        persist=True,
        session_factory=factory,
    )

    with patch("database.db._SESSION_FACTORY", factory):
        for page_mod in ("home", "analyze", "comparison", "review_explorer", "about"):
            at_page = AppTest.from_string(
                f"from pages import {page_mod}\n"
                "from utils.ui_helpers import inject_custom_css\n"
                "inject_custom_css()\n"
                f"{page_mod}.render()",
                default_timeout=60,
            )
            at_page.session_state["active_analysis_id"] = out1.analysis_id
            at_page.run()
            assert not at_page.exception


def test_confirm_product_restricted_fallback_opens_manual_paste_end_to_end(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'confirm_fallback.db').as_posix()}"
    factory = init_db(db_url)
    analyzer = SentimentAnalyzer(allow_fallback=True)
    with patch.object(
        analyzer, "_load_transformer_weights", side_effect=OSError("offline test")
    ):
        analyzer.load()

    unverified_flipkart_meta = ProductMetadata(
        status=RetrievalStatus.RESTRICTED_ACCESS,
        platform="Flipkart",
        product_id="MOBHPHNV4FA6ZKGF",
        product_name=UNVERIFIED_PRODUCT_NAME,
        product_url="https://dl.flipkart.com/s/Z3bW11uuuN",
        metadata_verified=False,
        url_slug_hint="Google Pixel 11 Obsidian 256 Gb",
        source_provider="Public Marketplace Metadata",
        http_status=200,
        message="Flipkart presented a CAPTCHA or bot-verification gate so live reviews could not be retrieved.",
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
        patch(
            "services.providers.public_metadata.PublicMetadataProvider.fetch_reviews",
            return_value=ProviderReviewResult(
                status=RetrievalStatus.RESTRICTED_ACCESS,
                provider_name="Public Marketplace Metadata",
                source_type="public_web_check",
                source_detail="Flipkart Public Page Check",
                product_name=UNVERIFIED_PRODUCT_NAME,
                http_status=200,
                message="Flipkart presented a CAPTCHA or bot-verification gate.",
            ),
        ),
    ):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["pending_product_metadata"] = unverified_flipkart_meta
        at.run()
        assert not at.exception
        assert any(UNVERIFIED_PRODUCT_NAME in w.value for w in at.warning)

        # Click Confirm Product -> retrieval fails cleanly and opens CSV/Manual/Demo fallback
        at.button(key="btn_confirm_product").click().run()
        assert not at.exception
        assert at.text_input(key="confirm_fb_csv_prod_name").value == "Google Pixel 11 Obsidian 256 Gb"
        assert at.selectbox(key="confirm_fb_csv_plat").value == "Flipkart"
        assert any("Demo / Sample Reviews" in info.value for info in at.info)

        # Paste reviews in fallback and analyze
        at.text_area(key="confirm_fb_man_man_area").set_value(
            "[5] Amazing camera and smooth OS!\n"
            "---\n"
            "[2] Battery drains fast on 5G."
        )
        at.button(key="confirm_fb_man_man_run").click().run()
        assert not at.exception
        active_id = at.session_state["active_analysis_id"]
        assert active_id is not None

    bundle = get_analysis_bundle(int(active_id), session_factory=factory)
    assert bundle is not None
    saved_summary, saved_df = bundle
    assert saved_summary["product_name"] == "Google Pixel 11 Obsidian 256 Gb"
    assert saved_summary["platform_name"] == "Flipkart"
    assert saved_summary["total_reviews"] == 2
    assert len(saved_df) == 2
