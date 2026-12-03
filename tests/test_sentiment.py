"""Tests for sentiment analysis model loading, inference, and fallback handling."""

from __future__ import annotations

from unittest.mock import patch

from models.sentiment_model import SentimentAnalyzer


def test_pretrained_multilingual_transformer_inference() -> None:
    analyzer = SentimentAnalyzer(allow_fallback=False)
    preds = analyzer.predict_batch(
        [
            "Awesome sound quality and superb battery life, totally worth it! 😊",
            "Worst product ever, stopped working in two days. Complete waste of money.",
            "Bahut badhiya product hai, paisa vasool!",
            "The package arrived today in a standard cardboard box.",
        ]
    )
    assert len(preds) == 4
    assert preds[0].label == "Positive"
    assert preds[1].label == "Negative"
    assert preds[2].label == "Positive"
    assert preds[0].used_fallback is False
    for pred in preds:
        prob_sum = pred.prob_positive + pred.prob_neutral + pred.prob_negative
        assert 0.98 <= prob_sum <= 1.02
        assert 0.0 <= pred.confidence <= 1.0


def test_offline_fallback_behavior_when_model_fails() -> None:
    analyzer = SentimentAnalyzer(
        model_name="nonexistent-org/definitely-missing-model-xyz",
        allow_fallback=True,
    )
    with patch.object(
        analyzer,
        "_load_transformer_weights",
        side_effect=OSError("Offline simulation"),
    ):
        res_pos = analyzer.predict_one("Great quality, very happy 👍")
        res_neg = analyzer.predict_one("Worst broken item, bahut bekar 😡")
    assert analyzer.is_fallback is True
    assert res_pos.used_fallback is True
    assert res_pos.label == "Positive"
    assert res_neg.label == "Negative"
