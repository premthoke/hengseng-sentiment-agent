# HengSeng & KRX Sentiment Price Prediction Agent

A Python multi-source sentiment and quantitative modeling pipeline that predicts next-day (`n+1`) asset prices across **HKEX (Hang Seng)** and **KRX (Korea Exchange)** using **Apify** social scraping, **Exa.ai** financial news, **causal UTC alignment**, **multilingual sentiment analysis**, **multi-method Support/Resistance**, and **leak-free walk-forward out-of-sample validation**.

---

## Architecture & Sources

### Tracked Assets (5 per Exchange)
- **HKEX (Hang Seng)** — Close: `16:00 HKT (UTC+8)`
  - `0700.HK` Tencent Holdings | `9988.HK` Alibaba Group | `3690.HK` Meituan | `1211.HK` BYD Company | `1810.HK` Xiaomi Corp
- **KRX (KOSPI)** — Close: `15:30 KST (UTC+9)`
  - `005930.KS` Samsung Electronics | `000660.KS` SK Hynix | `035420.KS` NAVER Corp | `005380.KS` Hyundai Motor | `373220.KS` LG Energy Solution

### Sentiment Sources (>= 2 per Exchange)
| Exchange | Social Sources (Apify) | News Source |
|---|---|---|
| **HKEX** | 1. **AAStocks** (`apify~cheerio-scraper`)<br>2. **ETNet** (`apify~cheerio-scraper`)<br>3. **LIHKG** (`apify~web-scraper`, best-effort) | **Exa.ai `/search`** |
| **KRX** | 1. **Naver Finance 종목토론실** (`apify~cheerio-scraper`)<br>2. **Blind 블라인드** (`apify~cheerio-scraper`) | **Exa.ai `/search`** |

---

## Key Engineering & Quantitative Features

1. **Strictly Causal UTC Alignment (`src/env_utils.py`)**
   - Every social post and news article is normalized to UTC and checked against the exchange's local close (`16:00 HKT` / `15:30 KST`). Posts arriving *after* close roll forward to the next trading day so zero future information leaks into `t -> t+1` features.
2. **Multilingual Engagement-Weighted Sentiment (`src/analysis/sentiment.py`)**
   - Custom financial lexicon supporting **English**, **Traditional Chinese / Cantonese HK slang** (`爆升`, `掃貨`, `北水`, `散水`, `蟹貨`, `止蝕`), and **Korean Naver forum slang** (`떡상`, `쌍끌이`, `가즈아`, `떡락`, `손절`, `투매`), with negation handling and `log1p(likes + 2*reposts + 0.05*views) * log1p(author_followers)` weighting.
   - Derived alpha features: **Retail vs. News Divergence**, **3-Day Sentiment Velocity**, and **10-Day Mention Z-Score**.
3. **Multi-Method Support & Resistance + Agent Position Sizing (`src/analysis/technicals.py`, `src/analysis/agent_reasoning.py`)**
   - Clusters swing-fractal pivots, volume-weighted price profile nodes, and floor pivot levels (`P/S1/S2/R1/R2`).
   - Emits `LONG` / `SHORT` / `FLAT` positions sized by conviction and OOS hit-rate credibility, with ATR-anchored stop-loss, take-profit, risk/reward ratio, and analyst rationale (optional `OPENAI_API_KEY` narrative polish).
4. **Walk-Forward Out-of-Sample Validation (`src/modeling/predictor.py`)**
   - Chronological expanding-window validation across the cross-asset panel (`train < test_date`), blending standardized `Ridge` + `GradientBoostingRegressor`.
   - Reports OOS Directional Accuracy (Hit Rate %), RMSE, MAE, Spearman Information Coefficient (IC), Walk-Forward Long/Short Sharpe Ratio, and 80% prediction intervals on `n+1`.
5. **Visual Dashboard (`src/reporting/visual_report.py`)**
   - Generates a self-contained HTML dashboard (`reports/hengseng_sentiment_report.html`) with embedded Matplotlib charts, exchange leaderboards sorted by social mentions & sentiment, deep-dive evidence cards, and OOS backtest verification tables, alongside `predictions.json` and `summary.csv`.

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys (for Live Scraping)
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
# Set APIFY_API_TOKEN and EXA_API_KEY inside .env
```

### 3. Run Pipeline
```bash
# Run offline reproducible demo (or auto-detects live if .env keys are present)
python main.py --mode demo --days 10

# Run live Apify + Exa + Yahoo Finance pipeline
python main.py --mode live --days 10
```

### 4. Run Tests
```bash
python -m unittest discover -s tests -v
```

---

## Reproducibility & Submission Info
- **Apify Actor IDs Used**:
  - `apify~cheerio-scraper` (AAStocks, ETNet, Naver Finance 종목토론실, Blind 블라인드)
  - `apify~web-scraper` (LIHKG Finance Channel, best-effort)
- **News API**: Exa.ai (`POST https://api.exa.ai/search`)
- **Price Data**: Yahoo Finance Daily OHLCV (`v8/finance/chart`)
