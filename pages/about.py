"""About Project page documenting architecture, providers, ML methodology, and ethics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.providers.registry import list_provider_statuses


def render() -> None:
    """Render the About Project documentation page."""
    st.title("About This Project")

    st.markdown(
        """
        ### Sentimart AI — E-Commerce Product Review Sentiment Analysis System
        This portfolio-grade NLP & Full-Stack ML application helps shoppers and analysts evaluate
        customer opinions across **Amazon India**, **Flipkart**, and **Meesho** without conflating
        star ratings with textual sentiment.

        ---
        ### 1. Product Confirmation & Modular ReviewProvider Architecture
        - **Two-Step Confirmation**: Submitting a product URL first detects the marketplace, extracts product metadata (`product_name`, `product_image_url`, `product_id`), and asks **"Is this the correct product?"** before running any review retrieval or sentiment analysis.
        - **Ethical & Permitted Data Retrieval**: Never bypasses CAPTCHAs, login walls, or rate limits, and never invents product names or fake reviews.
        - **Modular Providers (`services/providers/`)**: Supports optional API-key providers via environment variables / Streamlit Secrets alongside zero-cost public metadata, CSV Upload, Manual Review Paste, and clearly labeled Demo Sample datasets.
        """
    )

    st.dataframe(pd.DataFrame(list_provider_statuses()), use_container_width=True, hide_index=True)

    st.markdown(
        """
        ---
        ### 2. NLP Preprocessing Pipeline
        1. Exact & normalized text deduplication.
        2. Missing-value handling across title, description, rating, and date.
        3. HTML tag stripping and URL cleaning.
        4. Unicode normalization while preserving sentiment emojis and emphasis.
        5. Contraction expansion (`don't` → `do not`) and negation preservation (`not`, `never`, `nahi`, `mat`).
        6. NLTK tokenization and stopword removal for keyword analytics (keeping negation bigrams such as `not_good`).

        ---
        ### 3. Multilingual Sentiment Model & Scoring Formula
        - **Pretrained Model**: `lxyuan/distilbert-base-multilingual-cased-sentiments-student` (CPU-ready Hugging Face Transformer supporting English, Hindi, and Hinglish code-mixed reviews).
        - **Resilient Guard**: Falls back cleanly to NLTK VADER + Hinglish lexicon scoring only if Hugging Face weights cannot be reached offline, with transparent UI labeling.
        - **Overall Sentiment Score (0–100)** formula:
        """
    )
    st.latex(
        r"\text{Score} = \frac{1}{N} \sum_{i=1}^{N} \left(\frac{(P(\text{Positive})_i - P(\text{Negative})_i) + 1}{2}\right) \times 100"
    )
    st.markdown(
        """
        - **0** = unanimously high-confidence Negative, **50** = balanced/Neutral, **100** = unanimously high-confidence Positive.
        - **Average Customer Rating (1–5 stars)** is computed separately over rated reviews only.

        ---
        ### 4. Tech Stack
        - **Frontend**: Streamlit, Black & Red AI SaaS Theme (`#0B0B0B` / `#E50914`), Plotly, WordCloud
        - **Backend & Storage**: Python 3.12, Pandas, NumPy, SQLAlchemy, SQLite
        - **ML / NLP**: Hugging Face Transformers, PyTorch (CPU), NLTK, Scikit-learn, BeautifulSoup4
        - **Exports & Testing**: OpenPyXL (Excel), FPDF2 (PDF), Pytest
        """
    )
