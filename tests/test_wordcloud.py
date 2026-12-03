"""Tests for WordCloud generation across sentiments, themes, and empty/edge inputs."""

from __future__ import annotations

from unittest.mock import patch

import matplotlib
import pandas as pd

from pages.dashboard import _resolve_safe_colormap, generate_wordcloud_array


def test_wordcloud_colormaps_are_valid_in_matplotlib() -> None:
    for is_dark in (False, True):
        cmap = _resolve_safe_colormap(is_dark)
        assert cmap in matplotlib.colormaps


def test_wordcloud_positive_and_negative_reviews_light_and_dark() -> None:
    pos_df = pd.DataFrame(
        [
            {
                "sentiment_label": "Positive",
                "cleaned_text": "Amazing battery backup and crystal clear display",
                "keywords": ["amazing", "battery", "backup", "crystal", "clear", "display"],
            }
        ]
    )
    neg_df = pd.DataFrame(
        [
            {
                "sentiment_label": "Negative",
                "cleaned_text": "Worst bluetooth disconnection and poor build quality",
                "keywords": ["worst", "bluetooth", "disconnection", "poor", "build", "quality"],
            }
        ]
    )

    for df in (pos_df, neg_df):
        for is_dark in (False, True):
            arr, msg = generate_wordcloud_array(df, is_dark=is_dark)
            assert msg is None
            assert arr is not None
            assert arr.ndim == 3 and arr.shape[2] == 3


def test_wordcloud_handles_empty_and_insufficient_text_gracefully() -> None:
    empty_df = pd.DataFrame()
    arr, msg = generate_wordcloud_array(empty_df, is_dark=False)
    assert arr is None
    assert msg is not None

    blank_df = pd.DataFrame(
        [{"cleaned_text": "   ", "review_description": "", "keywords": []}]
    )
    arr2, msg2 = generate_wordcloud_array(blank_df, is_dark=True)
    assert arr2 is None
    assert msg2 is not None


def test_wordcloud_handles_internal_generation_error_gracefully() -> None:
    df = pd.DataFrame([{"cleaned_text": "good battery", "keywords": ["good", "battery"]}])
    with patch("pages.dashboard.WordCloud", side_effect=ValueError("Simulated cmap failure")):
        arr, msg = generate_wordcloud_array(df, is_dark=False)
    assert arr is None
    assert msg is not None
