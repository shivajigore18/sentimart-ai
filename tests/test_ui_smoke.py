"""Smoke tests verifying all Streamlit pages, dashboard rendering, and restricted access UI."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from database.db import get_analysis_bundle, init_db
from models.sentiment_model import SentimentAnalyzer
from pages import about, analyze, comparison, dashboard, home, review_explorer
from services.analysis import run_sentiment_pipeline
from services.base_adapter import AdapterResult, RetrievalStatus
from services.review_processor import parse_manual_reviews, parse_uploaded_csv

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_page_modules_import_cleanly() -> None:
    for mod in (home, analyze, dashboard, comparison, review_explorer, about):
        assert callable(mod.render)


def test_app_boots_without_exceptions() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not at.exception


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
st.session_state["theme_mode"] = "Light"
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
import streamlit as st
from pages import dashboard
st.session_state["theme_mode"] = "Light"
dashboard.render()
"""
    with patch("database.db._SESSION_FACTORY", factory):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["active_analysis_id"] = out.analysis_id
        at.run()
    assert not at.exception


def test_comparison_explorer_analyze_and_about_pages_render(tmp_path: Path) -> None:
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
        # Comparison (even with identical product+platform names!)
        at_comp = AppTest.from_string(
            "import streamlit as st\nfrom pages import comparison\nst.session_state['theme_mode']='Dark'\ncomparison.render()",
            default_timeout=60,
        ).run()
        assert not at_comp.exception

        # Review Explorer with search & filters
        at_exp = AppTest.from_string(
            "import streamlit as st\nfrom pages import review_explorer\nst.session_state['theme_mode']='Light'\nreview_explorer.render()",
            default_timeout=60,
        )
        at_exp.session_state["active_analysis_id"] = out1.analysis_id
        at_exp.run()
        assert not at_exp.exception

        # Analyze Product with simulated 429 inline fallback
        at_ana = AppTest.from_string(
            "import streamlit as st\nfrom pages import analyze\nst.session_state['theme_mode']='Light'\nanalyze.render()",
            default_timeout=60,
        )
        at_ana.session_state["last_adapter_result"] = AdapterResult(
            status=RetrievalStatus.RESTRICTED_ACCESS,
            platform="Flipkart",
            product_id="SMWXYZ",
            product_name="Noise Watch",
            product_url="https://www.flipkart.com/noise-watch/p/itm1?pid=SMWXYZ",
            http_status=429,
            retry_after_seconds=60,
            message="Flipkart rate-limited automated requests (HTTP 429).",
        )
        at_ana.run()
        assert not at_ana.exception

        # About page
        at_about = AppTest.from_string(
            "from pages import about\nabout.render()", default_timeout=60
        ).run()
        assert not at_about.exception


def test_amazon_and_flipkart_restricted_fallback_manual_paste_end_to_end(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'fallback_e2e.db').as_posix()}"
    factory = init_db(db_url)
    analyzer = SentimentAnalyzer(allow_fallback=True)
    with patch.object(
        analyzer, "_load_transformer_weights", side_effect=OSError("offline test")
    ):
        analyzer.load()

    amazon_captcha_res = AdapterResult(
        status=RetrievalStatus.RESTRICTED_ACCESS,
        platform="Amazon India",
        product_id="B09XS7JWHH",
        product_name="Sony WH-1000XM5 Headphones",
        product_url="https://www.amazon.in/dp/B09XS7JWHH",
        http_status=200,
        message=(
            "Identified product 'Sony WH-1000XM5 Headphones' on Amazon India, but "
            "Amazon India presented a CAPTCHA or bot-verification gate so live reviews could not be retrieved."
        ),
    )

    script = """
import streamlit as st
from pages import analyze
from utils.import_ui import sync_prefill_from_result
st.session_state["theme_mode"] = "Light"
if "did_sync" not in st.session_state:
    sync_prefill_from_result(st.session_state["last_adapter_result"])
    st.session_state["did_sync"] = True
analyze.render()
"""
    with (
        patch("database.db._SESSION_FACTORY", factory),
        patch("utils.import_ui.get_cached_analyzer", return_value=analyzer),
    ):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["last_adapter_result"] = amazon_captcha_res
        at.run()
        assert not at.exception
        assert any("Product Metadata Identified" in w.value for w in at.warning)
        assert at.text_input(key="url_fb_csv_prod_name").value == "Sony WH-1000XM5 Headphones"
        assert at.selectbox(key="url_fb_csv_plat").value == "Amazon India"
        assert at.text_input(key="url_fb_man_man_prod").value == "Sony WH-1000XM5 Headphones"
        assert at.selectbox(key="url_fb_man_man_plat").value == "Amazon India"

        # Simulate pasting reviews and submitting right inside the restricted fallback panel
        at.text_area(key="url_fb_man_man_area").set_value(
            "[5] Exceptional noise cancellation and super comfortable earcups!\n"
            "---\n"
            "[3] Build quality is okay, nothing extraordinary.\n"
            "---\n"
            "[1] Microphone stopped working after two weeks. Terrible."
        )
        at.button(key="url_fb_man_man_run").click().run()
        assert not at.exception
        active_id = at.session_state["active_analysis_id"]
        assert active_id is not None

    bundle = get_analysis_bundle(int(active_id), session_factory=factory)
    assert bundle is not None
    saved_summary, saved_df = bundle
    assert saved_summary["product_name"] == "Sony WH-1000XM5 Headphones"
    assert saved_summary["platform_name"] == "Amazon India"
    assert saved_summary["source_type"] == "manual_paste"
    assert saved_summary["total_reviews"] == 3
    assert set(saved_df["sentiment_label"]).issubset({"Positive", "Negative", "Neutral"})


def test_home_renders_restricted_fallback_panel_and_labels_demo_separately(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'home_fallback.db').as_posix()}"
    factory = init_db(db_url)
    flipkart_gate = AdapterResult(
        status=RetrievalStatus.RESTRICTED_ACCESS,
        platform="Flipkart",
        product_id="MOBHPHNV4FA6ZKGF",
        product_name="Google Pixel 11 Obsidian 256 Gb",
        product_url="https://dl.flipkart.com/s/Z3bW11uuuN",
        http_status=200,
        message=(
            "Identified product 'Google Pixel 11 Obsidian 256 Gb' on Flipkart, but "
            "Flipkart presented a CAPTCHA or bot-verification gate so live reviews could not be retrieved."
        ),
    )
    script = """
import streamlit as st
from pages import home
from utils.import_ui import sync_prefill_from_result
st.session_state["theme_mode"] = "Light"
sync_prefill_from_result(st.session_state["last_adapter_result"])
home.render()
"""
    with patch("database.db._SESSION_FACTORY", factory):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["last_adapter_result"] = flipkart_gate
        at.run()
    assert not at.exception
    assert any("Google Pixel 11 Obsidian 256 Gb" in w.value for w in at.warning)
    assert at.text_input(key="home_fb_csv_prod_name").value == "Google Pixel 11 Obsidian 256 Gb"
    assert at.selectbox(key="home_fb_csv_plat").value == "Flipkart"
    assert any("Demo / Sample Reviews" in info.value for info in at.info)


def test_csv_and_manual_flipkart_pipeline_persists_to_sqlite(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'flipkart_flow.db').as_posix()}"
    factory = init_db(db_url)

    analyzer = SentimentAnalyzer(allow_fallback=True)
    with patch.object(
        analyzer, "_load_transformer_weights", side_effect=OSError("offline test")
    ):
        analyzer.load()

    csv_payload = io.BytesIO(
        b"review_title,review_text,rating,review_date\n"
        b"Awesome display,Bright AMOLED screen and smooth UI!,5,2026-10-01\n"
        b"Poor strap,Strap irritated my skin and battery died fast.,1,2026-10-03\n"
    )
    csv_reviews, _ = parse_uploaded_csv(
        csv_payload, default_product_name="Flipkart SmartWatch", default_platform="Flipkart"
    )
    csv_out = run_sentiment_pipeline(
        raw_reviews=csv_reviews,
        product_name="Flipkart SmartWatch",
        platform_name="Flipkart",
        source_type="csv_upload",
        source_detail="CSV Upload (flipkart.csv)",
        analyzer=analyzer,
        persist=True,
        session_factory=factory,
    )
    assert csv_out.analysis_id is not None
    assert csv_out.summary["platform_name"] == "Flipkart"
    assert csv_out.summary["total_reviews"] == 2

    manual_reviews = parse_manual_reviews(
        "[5] Great value for money!\n---\n[2] Speaker volume is low.",
        product_name="Flipkart SmartWatch",
        platform_name="Flipkart",
    )
    man_out = run_sentiment_pipeline(
        raw_reviews=manual_reviews,
        product_name="Flipkart SmartWatch",
        platform_name="Flipkart",
        source_type="manual_paste",
        source_detail="Manual Multi-Review Paste",
        analyzer=analyzer,
        persist=True,
        session_factory=factory,
    )
    assert man_out.analysis_id is not None
    bundle = get_analysis_bundle(man_out.analysis_id, session_factory=factory)
    assert bundle is not None
    loaded_summary, loaded_df = bundle
    assert loaded_summary["platform_name"] == "Flipkart"
    assert len(loaded_df) == 2
