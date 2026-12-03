# Sentimart AI — E-Commerce Product Review Sentiment Analysis System

An end-to-end NLP and machine learning web application built with **Streamlit**, **Hugging Face Transformers**, **Plotly**, and **SQLite (SQLAlchemy)** to analyze customer reviews from **Amazon India**, **Flipkart**, and **Meesho**.

---

## Project Overview

Online shoppers often rely solely on aggregate star ratings, which frequently hide specific product complaints (e.g., battery drain, microphone quality, sizing issues, or faded fabric). **Sentimart AI** classifies individual customer reviews into **Positive**, **Negative**, and **Neutral** using a pretrained multilingual Transformer model, computes a calibrated **Overall Sentiment Score (0–100)** separately from star ratings, surfaces keyword insights, compares products side by side, and exports **CSV**, **Excel**, and **PDF** reports.

### Ethical & Compliant Retrieval Policy
Major e-commerce platforms enforce strict anti-bot protections and do not offer unrestricted public review scraping APIs.
- **No Bypassing**: Platform adapters never bypass CAPTCHAs, authentication, or anti-bot protections.
- **No Fabricated Data**: When automated retrieval is restricted, the app reports the exact status (`RESTRICTED_ACCESS`, `PUBLIC_METADATA_ONLY`, `UNAVAILABLE`, `NETWORK_ERROR`) and guides users to **Upload CSV**, **Paste Reviews Manually**, or use an **Authorized API Feed**.
- **Transparent Provenance**: Every dashboard, history entry, and report clearly displays the review source.

---

## Problem Statement

Shoppers and e-commerce analysts face three challenges when evaluating products across Indian marketplaces:
1. Star ratings alone do not explain *why* customers like or dislike a product.
2. Reviews frequently contain English, Hindi/Hinglish code-mixed phrasing, emojis, and negations (`"not good"`, `"clear nahi hai"`).
3. Comparing two products across different platforms (e.g., Amazon India vs. Flipkart) requires consistent normalization, deduplication, and scoring.

---

## Objectives

- Validate product URLs and identify supported platforms (**Amazon India**, **Flipkart**, **Meesho**) via modular adapters.
- Support permitted metadata/feed checks alongside reliable **CSV upload**, **manual multi-review paste**, and **labeled sample datasets**.
- Preprocess noisy review text while preserving negations, emojis, and Hinglish sentiment cues.
- Run CPU-friendly multilingual Transformer classification (`Positive`, `Negative`, `Neutral`) with confidence probabilities.
- Store products, reviews, predictions, and analysis runs in **SQLite** via **SQLAlchemy** without personal user data.
- Provide an interactive SaaS-style **Plotly** analytics dashboard, **Review Explorer**, **Product Comparison**, and **CSV / Excel / PDF** downloads.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend & UI** | Streamlit, Custom SaaS CSS (Light/Dark theme), Plotly, WordCloud |
| **Backend** | Python 3.12, Modular Service Layer, Pandas, NumPy |
| **ML & NLP** | Hugging Face Transformers, PyTorch (CPU), NLTK, Scikit-learn, BeautifulSoup4 |
| **Database** | SQLite, SQLAlchemy 2.x ORM |
| **Exports & Testing** | OpenPyXL (Excel), FPDF2 (PDF), Pytest |
| **Deployment** | Git, GitHub, Streamlit Community Cloud |

---

## System Architecture

```text
+-------------------------------------------------------------------+
|                   Streamlit Frontend (app.py)                     |
|  Home | Analyze Product | Dashboard | Comparison | Explorer | About|
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                     Backend Services (services/)                  |
|  - Platform Adapters: amazon.py, flipkart.py, meesho.py           |
|  - Review Processor: review_processor.py (CSV, manual, sample)    |
|  - Analysis Engine: analysis.py (KPIs, trends, keywords, compare) |
+-------------------------------------------------------------------+
          |                                         |
          v                                         v
+-----------------------------------+   +---------------------------+
|     ML & NLP Pipeline             |   |  Persistence (database/)  |
|  - utils/preprocessing.py         |   |  - SQLAlchemy ORM         |
|  - models/sentiment_model.py      |   |  - SQLite (sentiment.db)  |
|    (Multilingual DistilBERT +     |   |  - Products, Reviews,     |
|     VADER/Hinglish offline guard) |   |    SentimentResults,      |
+-----------------------------------+   |    AnalysisHistory        |
                                        +---------------------------+
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design notes.

---

## Project Structure

```text
sentimental-analysis/
├── app.py
├── requirements.txt
├── pytest.ini
├── README.md
├── .gitignore
├── .env.example
├── .python-version
├── .streamlit/
│   └── config.toml
├── config/
│   └── settings.py
├── data/
│   └── sample_reviews.csv
├── docs/
│   └── ARCHITECTURE.md
├── models/
│   └── sentiment_model.py
├── services/
│   ├── base_adapter.py
│   ├── amazon.py
│   ├── flipkart.py
│   ├── meesho.py
│   ├── review_processor.py
│   └── analysis.py
├── database/
│   ├── db.py
│   └── models.py
├── utils/
│   ├── preprocessing.py
│   ├── export.py
│   └── ui_helpers.py
├── pages/
│   ├── home.py
│   ├── analyze.py
│   ├── dashboard.py
│   ├── comparison.py
│   ├── review_explorer.py
│   └── about.py
└── tests/
    ├── test_data_validation.py
    ├── test_preprocessing.py
    ├── test_sentiment.py
    ├── test_analysis_and_db.py
    ├── test_export.py
    └── test_ui_smoke.py
```

---

## Installation & Local Execution (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone <YOUR_GITHUB_REPO_URL>
cd "sentimental analysis"

# 2. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure environment variables
Copy-Item .env.example .env

# 5. Run the test suite
pytest -v

# 6. Launch the Streamlit application
streamlit run app.py
```

---

## How to Use the Application

1. **Home**: Paste a product URL from Amazon India, Flipkart, or Meesho and click **Analyze Product**, or launch a one-click demo from the labeled sample products.
2. **Analyze Product**:
   - **Product URL**: Validates URL, detects platform & product ID, and queries permitted metadata/feeds.
   - **Upload CSV**: Download the CSV template or upload your own reviews CSV (`review_title`, `review_description`, `rating`, `review_date`).
   - **Paste Reviews**: Paste multiple reviews separated by `---` or blank lines (with optional `[5★]` prefixes).
   - **Sample Dataset**: Explore pre-loaded English + Hinglish sample datasets.
3. **Sentiment Dashboard**: Inspect KPIs, sentiment pie/bar charts, rating-vs-sentiment distribution, weekly trend over time, positive/negative keywords, word cloud, and download **CSV**, **Excel**, or **PDF** reports.
4. **Product Comparison**: Select two or more analyzed products to compare review volumes, sentiment percentages, star ratings, and overall scores side by side.
5. **Review Explorer**: Search reviews by keyword, filter by sentiment, and inspect per-class softmax probabilities.

---

## Machine Learning Methodology & Model Details

- **Pretrained Model**: [`lxyuan/distilbert-base-multilingual-cased-sentiments-student`](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student)
  - Distilled multilingual DistilBERT classifier trained on 3 sentiment classes (`Positive`, `Neutral`, `Negative`) across 100+ languages, supporting both English and Hinglish code-mixed text on CPU without a GPU.
  - Loaded once via `@st.cache_resource` with local cache priority and an explicit offline NLTK VADER + Hinglish lexicon fallback if Hugging Face Hub is unreachable.
- **NLP Preprocessing**:
  - Deduplication across normalized review text, missing-value handling, HTML tag removal (`BeautifulSoup4`), URL stripping, Unicode NFKC normalization, contraction expansion (`don't` → `do not`), emoji preservation for the transformer, and negation-aware bigram extraction (`not_good`, `nahi_hai`) for keyword charts.
- **Overall Sentiment Score (0–100) Formula**:
  $$\text{Score} = \frac{1}{N}\sum_{i=1}^{N}\left(\frac{(P(\text{Positive})_i - P(\text{Negative})_i) + 1}{2}\right) \times 100$$
  Customer star ratings (`1–5`) are aggregated separately as **Average Star Rating** and are never confused with model predictions.

---

## Screenshots

> Add screenshots of your live Streamlit dashboard here after deployment:
> - `docs/screenshots/home.png`
> - `docs/screenshots/dashboard.png`
> - `docs/screenshots/comparison.png`

---

## Deployment URL

> **Live App**: *Pending deployment on Streamlit Community Cloud (complete Phase 10 steps below to publish and paste your `https://<app-name>.streamlit.app` URL here).*

---

## Future Improvements

- Aspect-based sentiment analysis (ABSA) breaking scores into **Battery**, **Display**, **Build Quality**, **Pricing**, and **Delivery**.
- Fine-tuned Hinglish / Indian e-commerce domain adapter weights.
- PostgreSQL backend support for multi-user cloud persistence.
- Scheduled batch analysis for authorized seller/brand review feeds.
