"""Historical OHLCV price ingestion via Yahoo Finance v8 Chart API."""

from datetime import datetime, timezone
from typing import List

import requests

from config.assets import AssetConfig
from src.schemas import PriceBar


def fetch_yahoo_ohlcv(asset: AssetConfig, range_str: str = "3mo") -> List[PriceBar]:
    """
    Fetch daily OHLCV bars from Yahoo Finance without extra library dependencies.

    Returns bars sorted ascending by date_utc (YYYY-MM-DD).
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{asset.ticker}"
    params = {"interval": "1d", "range": range_str}
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HengSengSentimentAgent/1.0)"}

    resp = requests.get(url, params=params, headers=headers, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    result = (payload.get("chart") or {}).get("result")
    if not result:
        raise ValueError(f"Empty Yahoo Finance result for {asset.ticker}")

    series = result[0]
    timestamps = series.get("timestamp") or []
    quote = ((series.get("indicators") or {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    bars: List[PriceBar] = []
    for idx, ts in enumerate(timestamps):
        c = closes[idx] if idx < len(closes) else None
        o = opens[idx] if idx < len(opens) else None
        h = highs[idx] if idx < len(highs) else None
        l = lows[idx] if idx < len(lows) else None
        v = volumes[idx] if idx < len(volumes) else None
        if None in (c, o, h, l):
            continue
        dt_utc = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        bars.append(
            PriceBar(
                exchange=asset.exchange,
                ticker=asset.ticker,
                date_utc=dt_utc.strftime("%Y-%m-%d"),
                open=round(float(o), 2),
                high=round(float(h), 2),
                low=round(float(l), 2),
                close=round(float(c), 2),
                volume=float(v or 0.0),
            )
        )

    # Deduplicate by date_utc keeping latest bar
    by_date = {b.date_utc: b for b in bars}
    return [by_date[d] for d in sorted(by_date)]
