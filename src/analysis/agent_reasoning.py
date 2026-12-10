"""Agentic signal synthesis, position sizing, and explainable rationale generation."""

import os
from typing import Tuple

from config.assets import AssetConfig
from src.schemas import SupportResistance


def decide_direction_and_position(
    current_price: float,
    predicted_return_pct: float,
    composite_sentiment: float,
    retail_news_divergence: float,
    mention_zscore: float,
    rsi_14: float,
    atr_14: float,
    sr: SupportResistance,
    oos_hit_rate_pct: float,
) -> Tuple[str, str, float, float, float, float]:
    """
    Combine ML forecast, sentiment alignment, and S/R structure to size a position.

    Returns:
        direction, position, position_size_pct, stop_loss, take_profit, risk_reward_ratio
    """
    # Conviction blends ML n+1 prediction + composite sentiment
    conviction = 0.65 * (predicted_return_pct / 1.5) + 0.35 * composite_sentiment

    if predicted_return_pct >= 0.35 and composite_sentiment > 0.05:
        direction = "BULLISH"
    elif predicted_return_pct <= -0.35 and composite_sentiment < -0.05:
        direction = "BEARISH"
    elif predicted_return_pct >= 0.55:
        direction = "BULLISH"
    elif predicted_return_pct <= -0.55:
        direction = "BEARISH"
    else:
        direction = "NEUTRAL"

    # Position sizing gated by OOS hit-rate credibility & volatility
    atr_safe = max(atr_14, current_price * 0.01)
    quality_mult = max(0.35, min(1.25, oos_hit_rate_pct / 55.0))

    if direction == "BULLISH" and conviction > 0.18:
        position = "LONG"
        size_pct = round(min(15.0, max(2.5, abs(conviction) * 10.0 * quality_mult)), 1)
        stop_loss = round(max(sr.nearest_support * 0.992, current_price - 1.6 * atr_safe), 2)
        take_profit = round(max(sr.nearest_resistance, current_price + 2.2 * atr_safe), 2)
    elif direction == "BEARISH" and conviction < -0.18:
        position = "SHORT"
        size_pct = round(min(12.0, max(2.5, abs(conviction) * 9.0 * quality_mult)), 1)
        stop_loss = round(min(sr.nearest_resistance * 1.008, current_price + 1.6 * atr_safe), 2)
        take_profit = round(min(sr.nearest_support, current_price - 2.2 * atr_safe), 2)
    else:
        position = "FLAT"
        size_pct = 0.0
        stop_loss = round(sr.nearest_support, 2)
        take_profit = round(sr.nearest_resistance, 2)

    risk = abs(current_price - stop_loss)
    reward = abs(take_profit - current_price)
    rr_ratio = round(reward / max(risk, 1e-6), 2)

    # Guard against extreme retail euphoria when RSI > 72
    if position == "LONG" and rsi_14 > 74 and retail_news_divergence > 0.35:
        size_pct = round(size_pct * 0.6, 1)
    elif position == "LONG" and mention_zscore > 1.2 and retail_news_divergence < 0.25:
        size_pct = round(min(15.0, size_pct * 1.15), 1)

    return direction, position, size_pct, stop_loss, take_profit, rr_ratio


def build_agent_rationale(
    asset: AssetConfig,
    direction: str,
    position: str,
    predicted_return_pct: float,
    social_sentiment: float,
    news_sentiment: float,
    divergence: float,
    mention_zscore: float,
    sr: SupportResistance,
    rsi_14: float,
    oos_hit_rate_pct: float,
) -> str:
    """Produce a concise institutional analyst rationale (with optional OpenAI enhancement)."""
    div_note = (
        "Retail & news aligned"
        if abs(divergence) < 0.20
        else ("Retail more bullish than institutional news (crowding watch)" if divergence > 0 else "News more constructive than retail chatter (quiet accumulation)")
    )
    buzz_note = (
        f"elevated buzz (z={mention_zscore:+.2f})"
        if mention_zscore >= 0.8
        else f"steady chatter (z={mention_zscore:+.2f})"
    )

    base_rationale = (
        f"{asset.name} ({asset.ticker}) screens {direction} ({position}) with an n+1 forecast of "
        f"{predicted_return_pct:+.2f}%. Social sentiment ({social_sentiment:+.2f}) vs Exa news ({news_sentiment:+.2f}): "
        f"{div_note}; {buzz_note}. Price sits {sr.distance_to_support_pct:.1f}% above nearest support "
        f"({sr.nearest_support:,.2f}) and {sr.distance_to_resistance_pct:.1f}% below resistance "
        f"({sr.nearest_resistance:,.2f}) with RSI={rsi_14:.1f} and walk-forward OOS hit rate {oos_hit_rate_pct:.1f}%."
    )

    # Optional LLM polish if user configures OPENAI_API_KEY
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return base_rationale

    try:
        import requests

        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o-mini",
                "temperature": 0.2,
                "max_tokens": 110,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an Asian equities quant analyst. Rewrite the signal summary into 2 crisp sentences.",
                    },
                    {"role": "user", "content": base_rationale},
                ],
            },
            timeout=10,
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"].strip()
            if content:
                return content
    except Exception:
        pass
    return base_rationale
