"""About Project page documenting architecture, ML methodology, and ethics."""

from __future__ import annotations

import streamlit as st


def render() -> None:
    """Render the About Project documentation page."""
    st.title("About This Project")

    st.markdown(
        """
        ### E-Commerce Product Review Sentiment Analysis System
        This portfolio-grade NLP & Full-Stack ML application helps shoppers and analysts evaluate
        customer opinions across **Amazon India**, **Flipkart**, and **Meesho** without conflating
        star ratings with textual sentiment.

        ---
        ### 1. Ethical & Permitted Data Retrieval
        - Major marketplaces enforce strict anti-bot and CAPTCHA protections and do not offer unrestricted public review scraping APIs.
        - Our platform adapters (`services/amazon.py`, `services/flipkart.py`, `services/meesho.py`) **never** bypass CAPTCHAs, authentication, or anti-bot gates, and **never** fabricate fake reviews.
        - When automated access is restricted, users seamlessly analyze reviews via **CSV Upload**, **Manual Review Paste**, **Authorized API Feeds**, or clearly labeled **Sample Datasets**.
        - Every dashboard and report displays the exact **Review Source Provenance**.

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
        - **Frontend**: Streamlit, Custom SaaS CSS (Light/Dark theme), Plotly, WordCloud
        - **Backend & Storage**: Python 3.12, Pandas, NumPy, SQLAlchemy, SQLite
        - **ML / NLP**: Hugging Face Transformers, PyTorch (CPU), NLTK, Scikit-learn, BeautifulSoup4
        - **Exports & Testing**: OpenPyXL (Excel), FPDF2 (PDF), Pytest
        """
    )
