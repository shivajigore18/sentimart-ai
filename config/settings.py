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

    # Optional authorized external feed / official affiliate credentials
    amazon_api_key: str = os.getenv("AMAZON_API_KEY", "")
    amazon_partner_tag: str = os.getenv("AMAZON_PARTNER_TAG", "")
    flipkart_affiliate_id: str = os.getenv("FLIPKART_AFFILIATE_ID", "")
    flipkart_affiliate_token: str = os.getenv("FLIPKART_AFFILIATE_TOKEN", "")
    authorized_review_feed_url: str = os.getenv("AUTHORIZED_REVIEW_FEED_URL", "")
    authorized_review_feed_token: str = os.getenv("AUTHORIZED_REVIEW_FEED_TOKEN", "")

    # Optional third-party ReviewProvider API keys (read from env / Streamlit secrets only)
    serpapi_api_key: str = os.getenv("SERPAPI_API_KEY", "")
    rainforest_api_key: str = os.getenv("RAINFOREST_API_KEY", "")

    apify_api_token: str = os.getenv("APIFY_API_TOKEN", "")
    apify_amazon_actor_id: str = os.getenv("APIFY_AMAZON_ACTOR_ID", "")
    apify_flipkart_actor_id: str = os.getenv("APIFY_FLIPKART_ACTOR_ID", "")
    apify_meesho_actor_id: str = os.getenv("APIFY_MEESHO_ACTOR_ID", "")

    rapidapi_key: str = os.getenv("RAPIDAPI_KEY", "")
    rapidapi_amazon_url: str = os.getenv("RAPIDAPI_AMAZON_URL", "")
    rapidapi_amazon_host: str = os.getenv("RAPIDAPI_AMAZON_HOST", "")
    rapidapi_flipkart_url: str = os.getenv("RAPIDAPI_FLIPKART_URL", "")
    rapidapi_flipkart_host: str = os.getenv("RAPIDAPI_FLIPKART_HOST", "")
    rapidapi_meesho_url: str = os.getenv("RAPIDAPI_MEESHO_URL", "")
    rapidapi_meesho_host: str = os.getenv("RAPIDAPI_MEESHO_HOST", "")


settings = Settings()
