"""Asset universe, search queries, and Apify/Exa source configurations."""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class AssetConfig:
    """Configuration for a single tracked equity."""

    exchange: str  # "HKEX" or "KRX"
    ticker: str  # Yahoo Finance ticker e.g. "0700.HK", "005930.KS"
    local_code: str  # Exchange local code e.g. "0700", "005930"
    name: str
    currency: str
    cashtags: List[str]
    keywords: List[str]
    naver_code: str = ""
    aastocks_code: str = ""


@dataclass(frozen=True)
class ExchangeConfig:
    """Exchange metadata, trading close time, and Apify social sources."""

    code: str
    name: str
    timezone: str
    market_close_hour: int
    market_close_minute: int
    social_sources: List[str]
    telegram_channels: List[str] = field(default_factory=list)


APIFY_ACTORS: Dict[str, str] = {
    "cheerio": "apify~cheerio-scraper",
    "web": "apify~web-scraper",
    "telegram": "tri_angle~telegram-scraper",
}


EXCHANGES: Dict[str, ExchangeConfig] = {
    "HKEX": ExchangeConfig(
        code="HKEX",
        name="Hong Kong Stock Exchange (Hang Seng)",
        timezone="Asia/Hong_Kong",
        market_close_hour=16,
        market_close_minute=0,
        social_sources=["AAStocks", "ETNet", "LIHKG"],
        telegram_channels=["hkstocks_news", "hsi_trading_alerts"],
    ),
    "KRX": ExchangeConfig(
        code="KRX",
        name="Korea Exchange (KOSPI)",
        timezone="Asia/Seoul",
        market_close_hour=15,
        market_close_minute=30,
        social_sources=["Naver_Finance", "Blind", "Daum_Finance"],
        telegram_channels=["krx_stock_alerts", "kospi_research"],
    ),
}


ASSETS: List[AssetConfig] = [
    # --- HKEX (5 Hang Seng / HKEX Blue-Chip & Tech Assets) ---
    AssetConfig(
        exchange="HKEX",
        ticker="0700.HK",
        local_code="00700",
        name="Tencent Holdings",
        currency="HKD",
        cashtags=["$0700.HK", "$TCEHY", "#0700"],
        keywords=["Tencent", "0700", "騰訊", "700.HK"],
        aastocks_code="00700",
    ),
    AssetConfig(
        exchange="HKEX",
        ticker="9988.HK",
        local_code="09988",
        name="Alibaba Group",
        currency="HKD",
        cashtags=["$9988.HK", "$BABA", "#9988"],
        keywords=["Alibaba", "9988", "阿里巴巴", "BABA"],
        aastocks_code="09988",
    ),
    AssetConfig(
        exchange="HKEX",
        ticker="3690.HK",
        local_code="03690",
        name="Meituan",
        currency="HKD",
        cashtags=["$3690.HK", "#3690"],
        keywords=["Meituan", "3690", "美團", "3690.HK"],
        aastocks_code="03690",
    ),
    AssetConfig(
        exchange="HKEX",
        ticker="1211.HK",
        local_code="01211",
        name="BYD Company",
        currency="HKD",
        cashtags=["$1211.HK", "$BYDDY", "#1211"],
        keywords=["BYD", "1211", "比亞迪", "BYD Auto"],
        aastocks_code="01211",
    ),
    AssetConfig(
        exchange="HKEX",
        ticker="1810.HK",
        local_code="01810",
        name="Xiaomi Corp",
        currency="HKD",
        cashtags=["$1810.HK", "#1810"],
        keywords=["Xiaomi", "1810", "小米", "Xiaomi EV"],
        aastocks_code="01810",
    ),
    # --- KRX (5 KOSPI Flagship Assets) ---
    AssetConfig(
        exchange="KRX",
        ticker="005930.KS",
        local_code="005930",
        name="Samsung Electronics",
        currency="KRW",
        cashtags=["$005930.KS", "$SSNLF", "#005930"],
        keywords=["Samsung Electronics", "005930", "삼성전자", "삼전"],
        naver_code="005930",
    ),
    AssetConfig(
        exchange="KRX",
        ticker="000660.KS",
        local_code="000660",
        name="SK Hynix",
        currency="KRW",
        cashtags=["$000660.KS", "#000660"],
        keywords=["SK Hynix", "000660", "SK하이닉스", "하이닉스"],
        naver_code="000660",
    ),
    AssetConfig(
        exchange="KRX",
        ticker="035420.KS",
        local_code="035420",
        name="NAVER Corp",
        currency="KRW",
        cashtags=["$035420.KS", "#035420"],
        keywords=["NAVER", "035420", "네이버", "Naver Corp"],
        naver_code="035420",
    ),
    AssetConfig(
        exchange="KRX",
        ticker="005380.KS",
        local_code="005380",
        name="Hyundai Motor",
        currency="KRW",
        cashtags=["$005380.KS", "#005380"],
        keywords=["Hyundai Motor", "005380", "현대차", "현대자동차"],
        naver_code="005380",
    ),
    AssetConfig(
        exchange="KRX",
        ticker="373220.KS",
        local_code="373220",
        name="LG Energy Solution",
        currency="KRW",
        cashtags=["$373220.KS", "#373220"],
        keywords=["LG Energy Solution", "373220", "LG에너지솔루션", "엔솔"],
        naver_code="373220",
    ),
]


def get_assets_by_exchange(exchange: str) -> List[AssetConfig]:
    """Return assets filtered by exchange code."""
    return [asset for asset in ASSETS if asset.exchange == exchange]
