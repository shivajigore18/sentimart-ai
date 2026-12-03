"""Pretrained multilingual sentiment classification engine with CPU inference."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer

from config.settings import settings
from utils.preprocessing import map_emojis_to_tokens

logger = logging.getLogger(__name__)

# Lightweight Hinglish cues used only if offline fallback is triggered
_HINGLISH_POSITIVE = {
    "badhiya",
    "accha",
    "achha",
    "mast",
    "zabardast",
    "shandar",
    "vasool",
    "best",
    "superb",
    "awesome",
}
_HINGLISH_NEGATIVE = {
    "bekar",
    "bakwas",
    "ghatiya",
    "kharab",
    "nahi",
    "waste",
    "disappointed",
    "worst",
    "poor",
    "broken",
}


@dataclass
class SentimentPrediction:
    """Structured prediction output for one review."""

    label: str
    confidence: float
    prob_positive: float
    prob_neutral: float
    prob_negative: float
    model_name: str
    used_fallback: bool = False


class SentimentAnalyzer:
    """
    Wrapper around Hugging Face multilingual DistilBERT sentiment classifier.

    Runs cleanly on CPU without GPU, lazy-loads heavy torch/transformers
    dependencies on demand, and degrades gracefully to an offline NLTK VADER
    + Hinglish lexicon hybrid if model weights cannot be reached.
    """

    def __init__(self, model_name: str | None = None, allow_fallback: bool = True) -> None:
        self.model_name = model_name or settings.sentiment_model_name
        self.allow_fallback = allow_fallback
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._id2label: dict[int, str] = {}
        self._loaded_backend: str = "uninitialized"
        self._load_error: str | None = None
        self._vader: SentimentIntensityAnalyzer | None = None

    @property
    def active_model_name(self) -> str:
        """Human-readable identifier of whichever inference engine is active."""
        if self._loaded_backend == "transformer":
            return self.model_name
        if self._loaded_backend == "fallback":
            return "Offline VADER + Hinglish Lexicon Fallback"
        return self.model_name

    @property
    def is_fallback(self) -> bool:
        """Return True if the analyzer is currently running in offline fallback mode."""
        return self._loaded_backend == "fallback"

    def _load_transformer_weights(self) -> tuple[Any, Any, Any]:
        """Import torch/transformers lazily and load tokenizer + model onto CPU."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=True
            )
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)

        model.to("cpu")
        model.eval()
        return torch, tokenizer, model

    def load(self) -> None:
        """Load tokenizer and sequence classification weights onto CPU."""
        if self._loaded_backend != "uninitialized":
            return

        try:
            torch_mod, tokenizer, model = self._load_transformer_weights()
            self._torch = torch_mod
            self._tokenizer = tokenizer
            self._model = model
            raw_map = getattr(self._model.config, "id2label", {}) or {}
            self._id2label = {
                int(idx): self._canonicalize_label(str(lbl))
                for idx, lbl in raw_map.items()
            }
            self._loaded_backend = "transformer"
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("Failed to load transformer '%s': %s", self.model_name, exc)
            if not self.allow_fallback:
                raise RuntimeError(
                    f"Could not load sentiment model '{self.model_name}': {exc}"
                ) from exc
            self._init_fallback()

    def _init_fallback(self) -> None:
        """Initialize offline VADER fallback if Hugging Face download is unavailable."""
        try:
            self._vader = SentimentIntensityAnalyzer()
        except LookupError:
            self._vader = None
        self._loaded_backend = "fallback"

    @staticmethod
    def _canonicalize_label(label: str) -> str:
        """Normalize model config labels to Positive / Negative / Neutral."""
        low = label.strip().lower()
        if "pos" in low or low in {"label_2", "5 stars", "4 stars"}:
            return "Positive"
        if "neg" in low or low in {"label_0", "1 star", "2 stars"}:
            return "Negative"
        return "Neutral"

    def predict_one(self, text: str) -> SentimentPrediction:
        """Predict sentiment for a single review string."""
        return self.predict_batch([text])[0]

    def predict_batch(
        self, texts: Sequence[str], batch_size: int = 16
    ) -> list[SentimentPrediction]:
        """Classify a sequence of review texts into Positive, Negative, or Neutral."""
        if not texts:
            return []

        self.load()
        if self._loaded_backend == "transformer":
            return self._predict_with_transformer(texts, batch_size=batch_size)
        return [self._predict_with_fallback(t) for t in texts]

    def _predict_with_transformer(
        self, texts: Sequence[str], batch_size: int = 16
    ) -> list[SentimentPrediction]:
        """Run batched CPU inference with calibrated softmax probabilities."""
        assert self._tokenizer is not None and self._model is not None and self._torch is not None
        results: list[SentimentPrediction] = []

        for start in range(0, len(texts), batch_size):
            batch = [
                t if (t and t.strip()) else "neutral"
                for t in texts[start : start + batch_size]
            ]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            with self._torch.no_grad():
                logits = self._model(**encoded).logits
                probs = self._torch.softmax(logits, dim=-1).cpu().numpy()

            for row in probs:
                prob_map = {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0}
                for idx, val in enumerate(row):
                    canonical = self._id2label.get(idx, "Neutral")
                    prob_map[canonical] += float(val)

                best_label = max(prob_map, key=prob_map.get)  # type: ignore[arg-type]
                confidence = float(prob_map[best_label])
                results.append(
                    SentimentPrediction(
                        label=best_label,
                        confidence=round(confidence, 4),
                        prob_positive=round(prob_map["Positive"], 4),
                        prob_neutral=round(prob_map["Neutral"], 4),
                        prob_negative=round(prob_map["Negative"], 4),
                        model_name=self.model_name,
                        used_fallback=False,
                    )
                )
        return results

    def _predict_with_fallback(self, text: str) -> SentimentPrediction:
        """Deterministic offline fallback when transformer weights cannot be loaded."""
        cleaned = map_emojis_to_tokens(text or "")
        tokens = set(re.findall(r"[a-zA-Z']+", cleaned.lower()))

        compound = 0.0
        if self._vader is not None:
            scores = self._vader.polarity_scores(cleaned)
            compound = float(scores["compound"])
        else:
            pos_hits = len(
                tokens
                & (
                    _HINGLISH_POSITIVE
                    | {"good", "great", "amazing", "love", "happy", "worth", "nice"}
                )
            )
            neg_hits = len(
                tokens
                & (
                    _HINGLISH_NEGATIVE
                    | {"bad", "terrible", "awful", "hate", "slow", "broken", "useless"}
                )
            )
            if pos_hits + neg_hits > 0:
                compound = (pos_hits - neg_hits) / (pos_hits + neg_hits)

        hinglish_adj = (
            len(tokens & _HINGLISH_POSITIVE) - len(tokens & _HINGLISH_NEGATIVE)
        ) * 0.2
        compound = float(np.clip(compound + hinglish_adj, -1.0, 1.0))

        if compound >= 0.15:
            p_pos = 0.55 + 0.4 * compound
            p_neg = max(0.03, (1.0 - p_pos) * 0.25)
            p_neu = max(0.02, 1.0 - p_pos - p_neg)
            label = "Positive"
        elif compound <= -0.15:
            p_neg = 0.55 + 0.4 * abs(compound)
            p_pos = max(0.03, (1.0 - p_neg) * 0.25)
            p_neu = max(0.02, 1.0 - p_neg - p_pos)
            label = "Negative"
        else:
            p_neu = 0.65
            p_pos = 0.175 + max(0.0, compound) * 0.5
            p_neg = 1.0 - p_neu - p_pos
            label = "Neutral"

        conf = max(p_pos, p_neu, p_neg)
        return SentimentPrediction(
            label=label,
            confidence=round(float(conf), 4),
            prob_positive=round(float(p_pos), 4),
            prob_neutral=round(float(p_neu), 4),
            prob_negative=round(float(p_neg), 4),
            model_name=self.active_model_name,
            used_fallback=True,
        )


_GLOBAL_ANALYZER: SentimentAnalyzer | None = None


def get_sentiment_analyzer() -> SentimentAnalyzer:
    """Return a singleton SentimentAnalyzer instance for reuse across requests."""
    global _GLOBAL_ANALYZER
    if _GLOBAL_ANALYZER is None:
        _GLOBAL_ANALYZER = SentimentAnalyzer()
    return _GLOBAL_ANALYZER
