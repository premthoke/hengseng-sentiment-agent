"""Multilingual financial sentiment analyzer (English, Traditional Chinese/HK, Korean)."""

import math
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from config.assets import EXCHANGES, AssetConfig
from src.env_utils import align_post_to_trading_date
from src.schemas import NewsArticle, PriceBar, SocialPost

# Weighted financial lexicons (EN + HK Cantonese/Traditional Chinese + Korean)
BULLISH_LEXICON: Dict[str, float] = {
    # English
    "bullish": 1.2,
    "rally": 1.0,
    "breakout": 1.1,
    "outperform": 1.0,
    "upgrade": 1.1,
    "accumulation": 0.9,
    "surge": 1.1,
    "strong": 0.7,
    "beat": 0.9,
    "growth": 0.7,
    "rebound": 0.8,
    "upside": 0.9,
    "expansion": 0.8,
    "solid": 0.7,
    "momentum": 0.7,
    "catalyst": 0.8,
    "buy": 0.9,
    "long": 0.7,
    "undervalued": 0.9,
    "positive": 0.7,
    "rallies": 1.0,
    "lift": 0.7,
    "stronger": 0.8,
    # HK / Traditional Chinese
    "爆升": 1.4,
    "大升": 1.2,
    "升": 0.8,
    "睇好": 1.1,
    "突破": 1.1,
    "掃貨": 1.2,
    "買入": 1.0,
    "買盤": 0.9,
    "牛證": 0.9,
    "北水": 0.8,
    "強勢": 0.9,
    "勝預期": 1.2,
    "調高目標價": 1.2,
    "反彈": 0.8,
    "上移": 0.7,
    "上望": 0.9,
    "牛": 0.8,
    # Korean
    "떡상": 1.4,
    "급등": 1.3,
    "상승": 0.9,
    "가즈아": 1.1,
    "매수": 1.0,
    "쌍끌이": 1.2,
    "순매수": 1.1,
    "돌파": 1.1,
    "호재": 1.0,
    "서프라이즈": 1.2,
    "상향": 1.0,
    "강세": 0.9,
    "반등": 0.8,
    "상한가": 1.4,
    "저점 매수": 1.0,
    "완벽": 0.8,
}

BEARISH_LEXICON: Dict[str, float] = {
    # English
    "bearish": 1.2,
    "selloff": 1.2,
    "breakdown": 1.1,
    "downgrade": 1.1,
    "headwind": 0.9,
    "headwinds": 0.9,
    "pressure": 0.8,
    "miss": 0.9,
    "risk": 0.6,
    "overvalued": 0.9,
    "dump": 1.2,
    "weak": 0.8,
    "decline": 0.9,
    "cautious": 0.7,
    "downside": 0.9,
    "overhang": 0.9,
    "selling": 0.8,
    "short": 0.7,
    "drop": 0.9,
    "slump": 1.1,
    "fierce competition": 0.8,
    # HK / Traditional Chinese
    "插水": 1.3,
    "大跌": 1.2,
    "跌穿": 1.2,
    "跌": 0.8,
    "散水": 1.2,
    "蟹貨": 1.0,
    "止蝕": 1.1,
    "睇淡": 1.1,
    "轉弱": 1.0,
    "弱勢": 0.9,
    "減持": 1.0,
    "沽壓": 1.1,
    "空頭": 1.0,
    "熊": 0.8,
    "無力": 0.9,
    # Korean
    "떡락": 1.4,
    "급락": 1.3,
    "하락": 0.9,
    "매도": 1.0,
    "폭탄": 1.1,
    "이탈": 1.1,
    "손절": 1.1,
    "악재": 1.1,
    "하향": 1.0,
    "약세": 0.9,
    "투매": 1.2,
    "하한가": 1.4,
    "우려": 0.8,
    "부진": 0.9,
    "흘러내리": 1.0,
    "관망": 0.5,
}

NEGATIONS = {"not", "no", "never", "without", "無", "不", "沒", "非", "안", "못", "없"}
_LATIN_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def score_text_sentiment(text: str) -> float:
    """
    Score multilingual financial text in [-1.0, +1.0].

    Combines CJK/Korean substring matching with English token matching & basic negation.
    """
    if not text or not text.strip():
        return 0.0

    lower = text.lower()
    raw_score = 0.0
    hits = 0

    # 1. Multi-character / CJK / Korean phrase matching
    for phrase, weight in BULLISH_LEXICON.items():
        if not phrase.isascii():
            cnt = lower.count(phrase)
            if cnt > 0:
                raw_score += cnt * weight
                hits += cnt
    for phrase, weight in BEARISH_LEXICON.items():
        if not phrase.isascii():
            cnt = lower.count(phrase)
            if cnt > 0:
                raw_score -= cnt * weight
                hits += cnt

    # 2. ASCII word/phrase matching with 2-token negation window
    tokens = _LATIN_WORD_RE.findall(lower)
    for idx, tok in enumerate(tokens):
        negated = any(tokens[j] in NEGATIONS for j in range(max(0, idx - 2), idx))
        sign = -0.8 if negated else 1.0
        if tok in BULLISH_LEXICON:
            raw_score += sign * BULLISH_LEXICON[tok]
            hits += 1
        elif tok in BEARISH_LEXICON:
            raw_score -= sign * BEARISH_LEXICON[tok]
            hits += 1

    if hits == 0:
        return 0.0
    # Smoothly squash into [-1, 1] while preserving intensity
    return float(math.tanh(raw_score / (1.4 + 0.35 * hits)))


def compute_post_weight(post: SocialPost) -> float:
    """Engagement + author-credibility weight to downweight low-quality spam."""
    engagement = max(0, post.likes) + 2.0 * max(0, post.reposts) + 0.05 * max(0, post.views)
    credibility = 1.0 + 0.35 * math.log1p(max(0, post.author_followers))
    return (1.0 + math.log1p(engagement)) * credibility


def aggregate_daily_sentiment(
    asset: AssetConfig,
    bars: List[PriceBar],
    social_posts: List[SocialPost],
    news_articles: List[NewsArticle],
) -> Dict[str, Dict[str, float]]:
    """
    Align social posts and Exa news causally to trading bar dates and compute daily features.

    Returns mapping: date_utc -> dict of daily sentiment/engagement metrics.
    """
    ex_cfg = EXCHANGES[asset.exchange]
    trading_dates = [b.date_utc for b in bars]

    social_by_date: Dict[str, List[Tuple[float, float, SocialPost]]] = defaultdict(list)
    for post in social_posts:
        if post.ticker != asset.ticker:
            continue
        aligned_date = align_post_to_trading_date(
            post.timestamp_utc,
            ex_cfg.timezone,
            ex_cfg.market_close_hour,
            ex_cfg.market_close_minute,
            trading_dates=trading_dates,
        )
        sent = score_text_sentiment(post.text)
        wt = compute_post_weight(post)
        social_by_date[aligned_date].append((sent, wt, post))

    news_by_date: Dict[str, List[Tuple[float, float, NewsArticle]]] = defaultdict(list)
    for art in news_articles:
        if art.ticker != asset.ticker:
            continue
        aligned_date = align_post_to_trading_date(
            art.timestamp_utc,
            ex_cfg.timezone,
            ex_cfg.market_close_hour,
            ex_cfg.market_close_minute,
            trading_dates=trading_dates,
        )
        sent = score_text_sentiment(f"{art.title}. {art.text}")
        wt = 1.0 + max(0.0, art.exa_score)
        news_by_date[aligned_date].append((sent, wt, art))

    daily: Dict[str, Dict[str, float]] = {}
    mention_history: List[int] = []
    comp_history: List[float] = []

    for d in trading_dates:
        s_items = social_by_date.get(d, [])
        n_items = news_by_date.get(d, [])

        if s_items:
            weights = np.array([w for _, w, _ in s_items], dtype=float)
            scores = np.array([s for s, _, _ in s_items], dtype=float)
            social_sent = float(np.sum(weights * scores) / np.sum(weights))
            eng_sum = float(np.sum(weights))
        else:
            social_sent = 0.0
            eng_sum = 0.0

        if n_items:
            n_weights = np.array([w for _, w, _ in n_items], dtype=float)
            n_scores = np.array([s for s, _, _ in n_items], dtype=float)
            news_sent = float(np.sum(n_weights * n_scores) / np.sum(n_weights))
        else:
            news_sent = 0.0

        # Composite blends social retail pulse (60%) + Exa institutional news (40%)
        if s_items and n_items:
            composite = 0.60 * social_sent + 0.40 * news_sent
        elif s_items:
            composite = social_sent
        elif n_items:
            composite = news_sent
        else:
            composite = 0.0

        # Mention z-score vs trailing 10 bars (strictly causal)
        n_mentions = len(s_items)
        if len(mention_history) >= 3:
            tail = np.array(mention_history[-10:], dtype=float)
            std = float(np.std(tail))
            mention_z = float((n_mentions - np.mean(tail)) / std) if std > 1e-6 else 0.0
        else:
            mention_z = 0.0
        mention_history.append(n_mentions)

        # 3-day sentiment velocity (today vs trailing 3-day mean)
        if len(comp_history) >= 2:
            vel_3d = composite - float(np.mean(comp_history[-3:]))
        else:
            vel_3d = 0.0
        comp_history.append(composite)

        daily[d] = {
            "social_sentiment": social_sent,
            "news_sentiment": news_sent,
            "composite_sentiment": composite,
            "retail_news_divergence": social_sent - news_sent,
            "social_mentions": float(n_mentions),
            "news_mentions": float(len(n_items)),
            "engagement_log": float(math.log1p(eng_sum)),
            "mention_zscore": float(np.clip(mention_z, -4.0, 4.0)),
            "sentiment_velocity_3d": float(vel_3d),
            "has_signal": 1.0 if (s_items or n_items) else 0.0,
        }

    return daily
