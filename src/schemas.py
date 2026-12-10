"""Typed data schemas shared across ingestion, analysis, modeling, and reporting."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class SocialPost:
    """Normalized social media post aligned to UTC."""

    exchange: str
    ticker: str
    source: str
    post_id: str
    timestamp_utc: datetime
    text: str
    likes: int = 0
    reposts: int = 0
    views: int = 0
    author_followers: int = 0
    matched_query: str = ""
    url: str = ""


@dataclass
class NewsArticle:
    """Normalized Exa.ai news document aligned to UTC."""

    exchange: str
    ticker: str
    article_id: str
    timestamp_utc: datetime
    title: str
    text: str
    url: str
    source_domain: str = ""
    exa_score: float = 0.0


@dataclass
class PriceBar:
    """Daily OHLCV price bar with UTC trading date."""

    exchange: str
    ticker: str
    date_utc: str  # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class SupportResistance:
    """Multi-method support and resistance levels."""

    support_levels: List[float]
    resistance_levels: List[float]
    nearest_support: float
    nearest_resistance: float
    pivot_point: float
    distance_to_support_pct: float
    distance_to_resistance_pct: float


@dataclass
class ValidationFoldResult:
    """Single walk-forward out-of-sample test point."""

    date: str
    actual_close: float
    actual_next_close: float
    predicted_next_close: float
    actual_return_pct: float
    predicted_return_pct: float
    direction_correct: bool


@dataclass
class TickerAnalysis:
    """Complete per-ticker analytical output for n+1 prediction and reporting."""

    exchange: str
    ticker: str
    asset_name: str
    currency: str
    current_price: float
    predicted_next_price: float
    predicted_return_pct: float
    pred_interval_low: float
    pred_interval_high: float

    # Sentiment & social metrics
    social_mentions_10d: int
    news_mentions_10d: int
    social_sentiment: float
    news_sentiment: float
    composite_sentiment: float
    sentiment_velocity_3d: float
    retail_news_divergence: float
    mention_zscore: float
    direction: str  # BULLISH, BEARISH, NEUTRAL

    # Position & risk management
    position: str  # LONG, SHORT, FLAT
    position_size_pct: float
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float

    # Technicals & S/R
    support_resistance: SupportResistance
    rsi_14: float
    atr_14: float
    volatility_10d_pct: float

    # Validation metrics (out-of-sample)
    oos_directional_accuracy_pct: float
    oos_rmse_pct: float
    oos_mae_pct: float
    oos_ic_spearman: float
    oos_strategy_return_pct: float
    oos_sharpe_ratio: float
    backtest_points: List[ValidationFoldResult] = field(default_factory=list)

    # Evidence & creativity
    source_breakdown: Dict[str, int] = field(default_factory=dict)
    top_social_posts: List[Dict] = field(default_factory=list)
    top_news: List[Dict] = field(default_factory=list)
    agent_rationale: str = ""
    feature_importances: Dict[str, float] = field(default_factory=dict)
