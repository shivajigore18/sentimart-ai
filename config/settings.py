"""Application configuration and constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_CSV_PATH = DATA_DIR / "sample_reviews.csv"
HF_CACHE_DIR = BASE_DIR / ".hf_cache"
NLTK_DATA_DIR = BASE_DIR / "nltk_data"

load_dotenv(BASE_DIR / ".env")
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass(frozen=True)
class Settings:
    """Centralized runtime settings loaded from environment variables."""

    app_title: str = "Sentimart AI — E-Commerce Review Sentiment Analyzer"
    app_env: str = os.getenv("APP_ENV", "development")
    database_url: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{(DATA_DIR / 'sentiment_app.db').as_posix()}"
    )
    sentiment_model_name: str = os.getenv(
        "SENTIMENT_MODEL_NAME",
        "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
    )
    http_timeout_seconds: int = max(2, min(30, int(os.getenv("HTTP_TIMEOUT_SECONDS", "10"))))
    http_max_transient_retries: int = max(
        0, min(2, int(os.getenv("HTTP_MAX_TRANSIENT_RETRIES", "1")))
    )
    max_reviews_per_run: int = int(os.getenv("MAX_REVIEWS_PER_RUN", "500"))

    # Optional authorized external feed / API credentials
    amazon_api_key: str = os.getenv("AMAZON_API_KEY", "")
    amazon_partner_tag: str = os.getenv("AMAZON_PARTNER_TAG", "")
    flipkart_affiliate_id: str = os.getenv("FLIPKART_AFFILIATE_ID", "")
    flipkart_affiliate_token: str = os.getenv("FLIPKART_AFFILIATE_TOKEN", "")
    authorized_review_feed_url: str = os.getenv("AUTHORIZED_REVIEW_FEED_URL", "")
    authorized_review_feed_token: str = os.getenv("AUTHORIZED_REVIEW_FEED_TOKEN", "")


settings = Settings()
