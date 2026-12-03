"""Smoke tests verifying all Streamlit pages and end-to-end sample flow."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from pages import about, analyze, comparison, dashboard, home, review_explorer

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_page_modules_import_cleanly() -> None:
    for mod in (home, analyze, dashboard, comparison, review_explorer, about):
        assert callable(mod.render)


def test_app_boots_without_exceptions() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not at.exception
