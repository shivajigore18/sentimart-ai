"""NLP preprocessing pipeline preserving negations, emojis, and sentiment cues."""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from config.settings import NLTK_DATA_DIR
from services.base_adapter import RawReview

if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.I)
HTML_TAG_HINT = re.compile(r"<[a-zA-Z/][^>]*>")
MULTI_SPACE_PATTERN = re.compile(r"\s+")
NON_WORD_KEYWORD_PATTERN = re.compile(r"[^\w\s]", re.UNICODE)

# Negations and Hinglish sentiment-critical words must NEVER be removed as stopwords.
PRESERVED_NEGATIONS: set[str] = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "without",
    "cannot",
    "cant",
    "can't",
    "dont",
    "don't",
    "didnt",
    "didn't",
    "doesnt",
    "doesn't",
    "isnt",
    "isn't",
    "arent",
    "aren't",
    "wasnt",
    "wasn't",
    "werent",
    "weren't",
    "wont",
    "won't",
    "wouldnt",
    "wouldn't",
    "shouldnt",
    "shouldn't",
    "couldnt",
    "couldn't",
    "nahi",
    "nhi",
    "na",
    "mat",
}

DEFAULT_ENGLISH_STOPWORDS: set[str] = {
    "i",
    "me",
    "my",
    "myself",
    "we",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "it",
    "its",
    "itself",
    "they",
    "them",
    "their",
    "theirs",
    "what",
    "which",
    "who",
    "whom",
    "this",
    "that",
    "these",
    "those",
    "am",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "having",
    "do",
    "does",
    "did",
    "doing",
    "a",
    "an",
    "the",
    "and",
    "but",
    "if",
    "or",
    "because",
    "as",
    "until",
    "while",
    "of",
    "at",
    "by",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "will",
    "just",
    "should",
    "now",
    # Common Hinglish filler words (non-sentiment)
    "hai",
    "hain",
    "tha",
    "thi",
    "the",
    "ka",
    "ki",
    "ke",
    "ko",
    "se",
    "me",
    "mein",
    "aur",
    "bhi",
    "par",
    "pe",
    "liye",
    "karta",
    "karti",
    "hota",
    "hoti",
    "product",
    "item",
}

EMOJI_DESCRIPTION_MAP: dict[str, str] = {
    "😊": "happy",
    "😄": "happy",
    "😍": "love",
    "❤️": "love",
    "❤": "love",
    "👍": "thumbsup",
    "👌": "good",
    "🔥": "awesome",
    "⭐": "star",
    "🌟": "star",
    "💯": "perfect",
    "😞": "disappointed",
    "😡": "angry",
    "👎": "thumbsdown",
    "💔": "heartbroken",
    "😭": "sad",
    "😢": "sad",
    "😤": "frustrated",
}

CONTRACTION_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bwon't\b", re.I), "will not"),
    (re.compile(r"\bcan't\b", re.I), "cannot"),
    (re.compile(r"\bn't\b", re.I), " not"),
]


@dataclass
class ProcessedReview:
    """Cleaned review ready for transformer inference and keyword extraction."""

    review_id: str | None
    review_title: str
    review_description: str
    rating: float | None
    review_date: str | None
    product_name: str
    platform_name: str
    model_text: str
    normalized_text: str
    tokens: list[str]
    keywords: list[str]


def _get_stopwords() -> set[str]:
    """Load NLTK English stopwords merged with custom defaults, minus negations."""
    base = set(DEFAULT_ENGLISH_STOPWORDS)
    try:
        base.update(w.lower() for w in stopwords.words("english"))
    except LookupError:
        pass
    return base - PRESERVED_NEGATIONS


def strip_html(text: str) -> str:
    """Remove HTML tags and decode HTML entities safely."""
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    if HTML_TAG_HINT.search(unescaped):
        unescaped = BeautifulSoup(unescaped, "html.parser").get_text(separator=" ")
    return unescaped


def expand_negation_contractions(text: str) -> str:
    """Expand contractions like `don't` -> `do not` so negation tokens remain explicit."""
    result = text
    for pattern, repl in CONTRACTION_REPLACEMENTS:
        result = pattern.sub(repl, result)
    return result


def map_emojis_to_tokens(text: str) -> str:
    """Replace common sentiment emojis with readable tokens for keyword/lexicon analysis."""
    result = text
    for emoji_char, word in EMOJI_DESCRIPTION_MAP.items():
        if emoji_char in result:
            result = result.replace(emoji_char, f" {word} ")
    return result


def clean_for_model(text: str) -> str:
    """
    Lightly clean review text for pretrained Transformer inference.

    Strips HTML, URLs, and extra whitespace while preserving casing, emojis,
    punctuation emphasis, and negations that carry vital sentiment signal.
    """
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = strip_html(cleaned)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = MULTI_SPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def tokenize_text(text: str) -> list[str]:
    """Tokenize text using NLTK when available, falling back to Unicode regex tokenization."""
    if not text:
        return []
    try:
        tokens = word_tokenize(text)
    except LookupError:
        tokens = re.findall(r"[A-Za-z0-9']+|[!?.]", text)
    return [tok for tok in tokens if tok.strip()]


def normalize_for_keywords(text: str) -> tuple[str, list[str], list[str]]:
    """
    Produce normalized text, tokens, and negation-aware keywords for analytics.

    Returns (normalized_text, tokens, keywords).
    """
    cleaned = clean_for_model(text)
    expanded = expand_negation_contractions(cleaned)
    with_emoji_words = map_emojis_to_tokens(expanded)
    lowered = with_emoji_words.lower()
    no_punct = NON_WORD_KEYWORD_PATTERN.sub(" ", lowered)
    normalized = MULTI_SPACE_PATTERN.sub(" ", no_punct).strip()

    tokens = tokenize_text(normalized)
    stop_set = _get_stopwords()

    filtered_tokens: list[str] = []
    for tok in tokens:
        if len(tok) <= 1 and tok not in {"!"}:
            continue
        if tok in stop_set:
            continue
        filtered_tokens.append(tok)

    # Combine negation + next word into meaningful bigrams (e.g., "not_good", "nahi_hai")
    keywords: list[str] = []
    idx = 0
    while idx < len(filtered_tokens):
        tok = filtered_tokens[idx]
        if tok in PRESERVED_NEGATIONS and idx + 1 < len(filtered_tokens):
            keywords.append(f"{tok}_{filtered_tokens[idx + 1]}")
            idx += 2
        else:
            keywords.append(tok)
            idx += 1

    return normalized, filtered_tokens, keywords


def preprocess_reviews(
    raw_reviews: list[RawReview],
) -> tuple[list[ProcessedReview], int]:
    """
    Clean, validate, and deduplicate a list of RawReview objects.

    Returns (processed_reviews, duplicates_removed).
    """
    seen_keys: set[str] = set()
    processed: list[ProcessedReview] = []
    duplicates_removed = 0

    for item in raw_reviews:
        title = clean_for_model(item.review_title or "")
        desc = clean_for_model(item.review_description or "")

        if not title and not desc:
            continue

        if title and desc and title.lower() not in desc.lower():
            combined = f"{title}. {desc}"
        else:
            combined = desc or title

        dedup_key = re.sub(r"\W+", "", combined.lower())
        if not dedup_key:
            continue
        if dedup_key in seen_keys:
            duplicates_removed += 1
            continue
        seen_keys.add(dedup_key)

        normalized, tokens, keywords = normalize_for_keywords(combined)
        processed.append(
            ProcessedReview(
                review_id=item.review_id,
                review_title=title,
                review_description=desc,
                rating=item.rating,
                review_date=item.review_date,
                product_name=(item.product_name or "").strip() or "Unnamed Product",
                platform_name=(item.platform_name or "").strip() or "Custom",
                model_text=combined,
                normalized_text=normalized,
                tokens=tokens,
                keywords=keywords,
            )
        )

    return processed, duplicates_removed


def top_keywords(keyword_lists: list[list[str]], limit: int = 15) -> list[tuple[str, int]]:
    """Aggregate most frequent meaningful keywords across a collection of reviews."""
    counter: Counter[str] = Counter()
    for kws in keyword_lists:
        counter.update(kws)
    return counter.most_common(limit)
