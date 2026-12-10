"""Exa.ai financial news ingestion client."""

import hashlib
import os
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from urllib.parse import urlparse

import requests

from config.assets import ASSETS, AssetConfig
from src.env_utils import parse_to_utc
from src.schemas import NewsArticle


class ExaNewsClient:
    """Fetches recent asset-specific financial news using Exa.ai /search API."""

    ENDPOINT = "https://api.exa.ai/search"

    def __init__(self, api_key: Optional[str] = None, timeout_sec: int = 30):
        self.api_key = api_key or os.environ.get("EXA_API_KEY", "")
        self.timeout_sec = timeout_sec
        self.session = requests.Session()

    def fetch_asset_news(
        self, asset: AssetConfig, lookback_days: int = 10, num_results: int = 8
    ) -> List[NewsArticle]:
        """Query Exa.ai for recent financial news on a single equity."""
        if not self.api_key or self.api_key == "your_exa_api_key_here":
            raise ValueError("EXA_API_KEY is missing or placeholder.")

        start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        exchange_label = "Hong Kong stock HKEX" if asset.exchange == "HKEX" else "Korea stock KRX KOSPI"
        query = f"{asset.name} {asset.ticker} {exchange_label} stock earnings outlook news"

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
        }
        payload = {
            "query": query,
            "type": "auto",
            "numResults": num_results,
            "startPublishedDate": start_date,
            "contents": {
                "highlights": {"numSentences": 3},
                "text": {"maxCharacters": 1000},
            },
        }
        resp = self.session.post(self.ENDPOINT, json=payload, headers=headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        data = resp.json()

        articles: List[NewsArticle] = []
        for item in data.get("results", []):
            title = (item.get("title") or "").strip()
            highlights = " ".join(item.get("highlights") or [])
            body = (item.get("text") or "").strip()
            combined = f"{title}. {highlights or body}".strip()
            if not combined:
                continue

            url = item.get("url") or ""
            domain = urlparse(url).netloc
            ts = parse_to_utc(item.get("publishedDate"), default_tz="UTC")
            art_id = hashlib.sha1(f"{asset.ticker}|{url}|{title}".encode("utf-8")).hexdigest()[:16]
            articles.append(
                NewsArticle(
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    article_id=art_id,
                    timestamp_utc=ts,
                    title=title or asset.name,
                    text=combined,
                    url=url,
                    source_domain=domain,
                    exa_score=float(item.get("score") or 0.0),
                )
            )
        return articles

    def fetch_all(self, lookback_days: int = 10, num_results: int = 8) -> List[NewsArticle]:
        """Fetch Exa news for all configured HKEX and KRX assets."""
        all_articles: List[NewsArticle] = []
        for asset in ASSETS:
            try:
                all_articles.extend(
                    self.fetch_asset_news(asset, lookback_days=lookback_days, num_results=num_results)
                )
            except Exception as exc:
                print(f"[Exa WARN] {asset.ticker}: {exc}")
        return all_articles
