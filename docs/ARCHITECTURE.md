# System Architecture — E-Commerce Product Review Sentiment Analysis System

## 1. Overview
This application analyzes customer reviews from Indian e-commerce platforms (**Amazon India**, **Flipkart**, **Meesho**) to classify review sentiment (**Positive**, **Negative**, **Neutral**), compute an overall sentiment score (`0–100`), surface keyword insights, and compare products side by side.

## 2. Ethical & Compliant Data Retrieval Policy
Major e-commerce sites restrict automated scraping and do not expose unrestricted public review APIs.
- **No CAPTCHA / Anti-Bot Bypass**: Platform adapters never bypass CAPTCHAs, login gates, WAFs, or rate limits.
- **No Fabricated Reviews**: When live retrieval is blocked or unavailable, adapters return a structured status (`RESTRICTED_ACCESS`, `UNAVAILABLE`, `MISSING_REVIEWS`, etc.).
- **Three Supported Input Channels**:
  1. **Authorized API / Public Metadata Adapter** (when configured or openly available without bypassing protections)
  2. **CSV Upload** (with schema validation and downloadable template)
  3. **Manual Multi-Review Paste** (plus a clearly labeled demo sample dataset for exploration)
- **Provenance Tracking**: Every analysis run stores and displays `source_type` and `source_detail`.

## 3. High-Level System Architecture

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
|  - Review Processor: review_processor.py (CSV, manual, validation) |
|  - Analysis Engine: analysis.py (metrics, trends, keywords, score)|
+-------------------------------------------------------------------+
          |                                         |
          v                                         v
+-----------------------------------+   +---------------------------+
|     ML & NLP Pipeline             |   |  Persistence (database/)  |
|  - utils/preprocessing.py         |   |  - SQLAlchemy ORM         |
|  - models/sentiment_model.py      |   |  - SQLite (sentiment.db)  |
|    (Multilingual DistilBERT +     |   |  - Products, Reviews,     |
|     VADER/Lexicon offline guard)  |   |    SentimentResults,      |
+-----------------------------------+   |    AnalysisHistory        |
                                        +---------------------------+
```

## 4. Sentiment Scoring Methodology
For each review $i$, the transformer outputs class probabilities $(P_{\text{pos}}, P_{\text{neu}}, P_{\text{neg}})$:
- **Predicted Label**: $\arg\max(P_{\text{pos}}, P_{\text{neu}}, P_{\text{neg}})$
- **Confidence Score**: $\max(P_{\text{pos}}, P_{\text{neu}}, P_{\text{neg}}) \in [0, 1]$
- **Overall Sentiment Score (0–100)**:
  $$\text{Score} = \frac{1}{N}\sum_{i=1}^{N} \left(\frac{(P_{\text{pos},i} - P_{\text{neg},i}) + 1}{2}\right) \times 100$$
Star ratings (`1–5`) are aggregated separately as **Average Customer Rating** and are never conflated with model predictions.

## 5. Planned Directory Layout
```text
sentiment-analysis/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── docs/
│   └── ARCHITECTURE.md
├── config/
│   └── settings.py
├── data/
│   └── sample_reviews.csv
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
│   └── export.py
├── pages/
│   ├── home.py
│   ├── analyze.py
│   ├── dashboard.py
│   ├── comparison.py
│   ├── review_explorer.py
│   └── about.py
└── tests/
    ├── test_sentiment.py
    ├── test_preprocessing.py
    ├── test_data_validation.py
    ├── test_analysis_and_db.py
    └── test_export.py
```
