"""Realistic multilingual demo dataset generator for offline reproducibility and testing."""

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple

import numpy as np
import pytz

from config.assets import ASSETS, EXCHANGES, AssetConfig
from src.schemas import NewsArticle, PriceBar, SocialPost

# Realistic starting anchor prices & sentiment regimes per asset
_ASSET_PROFILES: Dict[str, Dict] = {
    "0700.HK": {"base": 412.0, "drift": 0.0022, "vol": 0.017, "bias": 0.45, "buzz": 1.35},
    "9988.HK": {"base": 86.5, "drift": 0.0014, "vol": 0.021, "bias": 0.25, "buzz": 1.20},
    "3690.HK": {"base": 168.0, "drift": -0.0010, "vol": 0.024, "bias": -0.20, "buzz": 1.05},
    "1211.HK": {"base": 274.0, "drift": 0.0028, "vol": 0.019, "bias": 0.55, "buzz": 1.40},
    "1810.HK": {"base": 28.4, "drift": 0.0019, "vol": 0.023, "bias": 0.35, "buzz": 1.50},
    "005930.KS": {"base": 57800.0, "drift": -0.0012, "vol": 0.016, "bias": -0.30, "buzz": 1.55},
    "000660.KS": {"base": 184500.0, "drift": 0.0026, "vol": 0.022, "bias": 0.52, "buzz": 1.45},
    "035420.KS": {"base": 198000.0, "drift": 0.0010, "vol": 0.018, "bias": 0.18, "buzz": 0.95},
    "005380.KS": {"base": 221000.0, "drift": -0.0008, "vol": 0.017, "bias": -0.15, "buzz": 0.90},
    "373220.KS": {"base": 389000.0, "drift": -0.0018, "vol": 0.025, "bias": -0.40, "buzz": 1.15},
}

_HK_BULLISH_POSTS = [
    "{kw} 業績勝預期，大行調高目標價，今日北水瘋狂掃貨！突破阻力位有望再升 💪",
    "{tag} strong cloud and gaming margin expansion, accumulation near support looks solid.",
    "{kw} 成交放大配合買盤，牛證重貨區上移，短線繼續睇好買入！",
    "Institutional flow turning positive on {kw}; AI monetization catalyst underestimated.",
]
_HK_BEARISH_POSTS = [
    "{kw} 走勢轉弱跌穿支持位，散水味濃，小心蟹貨止蝕。",
    "{tag} margin pressure and fierce competition weighing on Q4 guidance, bearish setup.",
    "{kw} 成交縮量反彈無力，空頭加倉，短線建議觀望或減持。",
]
_KR_BULLISH_POSTS = [
    "{kw} 외국인 기관 쌍끌이 매수세 유입! HBM 실적 서프라이즈 기대감에 떡상 가즈아",
    "{tag} strong semiconductor/AI demand cycle; breakout above resistance confirms uptrend.",
    "{kw} 저점 매수 타이밍, 목표가 상향 리포트 줄줄이 나오네요 매수 유지!",
    "{kw} 수급 완벽하고 거래량 터지면서 상승 추세 전환 확인했습니다.",
]
_KR_BEARISH_POSTS = [
    "{kw} 외인 매도 폭탄에 지지선 이탈 우려, 단기 손절 대응 필요해 보입니다.",
    "{tag} weak margin outlook and inventory overhang causing persistent selling pressure.",
    "{kw} 거래량 없이 흘러내리네요 떡락 조심하고 관망해야 할 듯.",
]


def _seed_for(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


def generate_demo_bundle(
    trading_days: int = 60, social_lookback_days: int = 10
) -> Tuple[Dict[str, List[PriceBar]], List[SocialPost], List[NewsArticle]]:
    """
    Generate aligned OHLCV bars, social posts (2+ sources/exchange), and Exa-style news.

    Crucially, sentiment on day t carries noisy predictive correlation with r_{t+1}
    so walk-forward out-of-sample tests demonstrate realistic signal evaluation.
    """
    end_dt = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    # Build business days walking backwards so biz_dates[-1] is always today / latest weekday
    biz_dates: List[datetime] = []
    cursor = end_dt
    while len(biz_dates) < trading_days:
        if cursor.weekday() < 5:
            biz_dates.append(cursor)
        cursor -= timedelta(days=1)
    biz_dates.reverse()

    bars_by_ticker: Dict[str, List[PriceBar]] = {}
    all_social: List[SocialPost] = []
    all_news: List[NewsArticle] = []

    for asset in ASSETS:
        rng = np.random.default_rng(_seed_for(asset.ticker))
        prof = _ASSET_PROFILES[asset.ticker]
        ex_cfg = EXCHANGES[asset.exchange]

        # Generate latent sentiment factor per day that leads next-day return slightly
        latent_sent = np.clip(
            prof["bias"] * 0.45 + rng.normal(0.0, 0.42, size=trading_days), -0.95, 0.95
        )
        # Smooth AR(1) sentiment persistence
        for i in range(1, trading_days):
            latent_sent[i] = np.clip(0.45 * latent_sent[i - 1] + 0.55 * latent_sent[i], -0.95, 0.95)

        price = prof["base"]
        bars: List[PriceBar] = []
        base_vol = 8_500_000 if asset.exchange == "HKEX" else 11_200_000

        for idx, dt in enumerate(biz_dates):
            prev_sent = latent_sent[idx - 1] if idx > 0 else prof["bias"] * 0.3
            ret = prof["drift"] + 0.014 * prev_sent + rng.normal(0.0, prof["vol"])
            open_p = price * (1.0 + rng.normal(0.0, 0.003))
            close_p = price * float(np.exp(ret))
            high_p = max(open_p, close_p) * (1.0 + abs(rng.normal(0.004, 0.004)))
            low_p = min(open_p, close_p) * (1.0 - abs(rng.normal(0.004, 0.004)))
            vol = base_vol * prof["buzz"] * (1.0 + 0.8 * abs(latent_sent[idx]) + rng.uniform(0.0, 0.6))
            bars.append(
                PriceBar(
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    date_utc=dt.strftime("%Y-%m-%d"),
                    open=round(open_p, 2),
                    high=round(high_p, 2),
                    low=round(low_p, 2),
                    close=round(close_p, 2),
                    volume=round(vol, 0),
                )
            )
            price = close_p

            # Emit social posts for the active window + historical training window so OOS validation has features
            if idx >= trading_days - 45:
                in_recent_10d = idx >= trading_days - social_lookback_days
                n_posts = int(
                    max(4, round((12 if in_recent_10d else 7) * prof["buzz"] * (0.8 + abs(latent_sent[idx]))))
                )
                sources = ex_cfg.social_sources
                ex_tz = pytz.timezone(ex_cfg.timezone)
                for p_i in range(n_posts):
                    src = sources[p_i % len(sources)]
                    # Sample timestamp strictly BEFORE market close in local exchange time, then convert to UTC
                    local_hour = int(rng.integers(10, ex_cfg.market_close_hour))
                    local_min = int(rng.integers(0, 59))
                    local_dt = ex_tz.localize(
                        datetime(dt.year, dt.month, dt.day, local_hour, local_min, 0)
                    )
                    post_ts = local_dt.astimezone(timezone.utc)
                    # Determine polarity driven by latent_sent[idx]
                    p_bull = 0.5 + 0.42 * latent_sent[idx]
                    is_bull = rng.random() < p_bull
                    if asset.exchange == "HKEX":
                        pool = _HK_BULLISH_POSTS if is_bull else _HK_BEARISH_POSTS
                    else:
                        pool = _KR_BULLISH_POSTS if is_bull else _KR_BEARISH_POSTS

                    kw = asset.keywords[p_i % len(asset.keywords)]
                    tag = asset.cashtags[p_i % len(asset.cashtags)]
                    text = pool[p_i % len(pool)].format(kw=kw, tag=tag)
                    likes = int(rng.integers(5, 160) * (1.5 if is_bull == (latent_sent[idx] > 0) else 0.7))
                    reposts = int(rng.integers(0, 35))
                    views = int(likes * rng.uniform(12, 45) + rng.integers(100, 1200))
                    followers = int(rng.integers(40, 18000))

                    all_social.append(
                        SocialPost(
                            exchange=asset.exchange,
                            ticker=asset.ticker,
                            source=src,
                            post_id=f"demo_{asset.ticker}_{idx}_{p_i}",
                            timestamp_utc=post_ts,
                            text=text,
                            likes=likes,
                            reposts=reposts,
                            views=views,
                            author_followers=followers,
                            matched_query=tag,
                            url=f"https://example.com/{src.lower()}/{asset.local_code}/{idx}/{p_i}",
                        )
                    )

                # Emit Exa-style news articles (every 1-2 days, denser in last 10 days)
                if in_recent_10d or (idx % 2 == 0):
                    n_news = 2 if in_recent_10d else 1
                    for n_i in range(n_news):
                        news_bull = rng.random() < (0.5 + 0.35 * latent_sent[idx])
                        headline = (
                            f"{asset.name} ({asset.ticker}) rallies as analysts lift margin and AI demand forecasts"
                            if news_bull
                            else f"{asset.name} ({asset.ticker}) faces near-term headwinds amid sector rotation"
                        )
                        body = (
                            f"{headline}. Institutional flows and fundamental guidance point to "
                            f"{'stronger revenue momentum and breakout potential' if news_bull else 'cautious valuation pressure and downside risk'}."
                        )
                        news_ts = dt.replace(hour=4 + n_i * 2, minute=15)
                        all_news.append(
                            NewsArticle(
                                exchange=asset.exchange,
                                ticker=asset.ticker,
                                article_id=f"exa_demo_{asset.ticker}_{idx}_{n_i}",
                                timestamp_utc=news_ts,
                                title=headline,
                                text=body,
                                url=f"https://news.example.com/{asset.ticker.lower()}/{idx}/{n_i}",
                                source_domain="reuters.com" if n_i == 0 else "bloomberg.com",
                                exa_score=round(float(rng.uniform(0.78, 0.96)), 3),
                            )
                        )

        bars_by_ticker[asset.ticker] = bars

    return bars_by_ticker, all_social, all_news
