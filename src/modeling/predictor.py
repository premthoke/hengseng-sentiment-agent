"""Leak-free walk-forward ensemble model for n+1 return & price prediction."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from config.assets import AssetConfig
from src.analysis.agent_reasoning import build_agent_rationale, decide_direction_and_position
from src.analysis.sentiment import aggregate_daily_sentiment, score_text_sentiment
from src.analysis.technicals import compute_daily_technicals, compute_support_resistance
from src.schemas import (
    NewsArticle,
    PriceBar,
    SocialPost,
    TickerAnalysis,
    ValidationFoldResult,
)

FEATURE_COLS = [
    "social_sentiment",
    "news_sentiment",
    "composite_sentiment",
    "retail_news_divergence",
    "sentiment_velocity_3d",
    "mention_zscore",
    "engagement_log",
    "ret_1d",
    "ret_5d",
    "rsi_14",
    "atr_pct",
    "volatility_10d",
    "volume_ratio",
    "bb_zscore",
]


class SentimentEnsembleModel:
    """Blended Ridge + GradientBoostingRegressor with causal StandardScaler."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.ridge = Ridge(alpha=8.0, random_state=42)
        self.gbr = GradientBoostingRegressor(
            n_estimators=65,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.85,
            random_state=42,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray = None) -> None:
        X_scaled = self.scaler.fit_transform(X)
        self.ridge.fit(X_scaled, y, sample_weight=sample_weight)
        self.gbr.fit(X_scaled, y, sample_weight=sample_weight)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        pred_lin = self.ridge.predict(X_scaled)
        pred_tree = self.gbr.predict(X_scaled)
        return np.clip(0.45 * pred_lin + 0.55 * pred_tree, -0.08, 0.08)

    def feature_importances(self) -> Dict[str, float]:
        tree_imp = np.abs(self.gbr.feature_importances_)
        lin_imp = np.abs(self.ridge.coef_)
        lin_imp = lin_imp / max(float(np.sum(lin_imp)), 1e-8)
        blended = 0.6 * tree_imp + 0.4 * lin_imp
        total = max(float(np.sum(blended)), 1e-8)
        return {
            col: round(float(val / total * 100.0), 2)
            for col, val in sorted(zip(FEATURE_COLS, blended), key=lambda kv: kv[1], reverse=True)
        }


def run_pipeline_modeling(
    assets: List[AssetConfig],
    bars_by_ticker: Dict[str, List[PriceBar]],
    social_posts: List[SocialPost],
    news_articles: List[NewsArticle],
    lookback_days: int = 10,
) -> Tuple[List[TickerAnalysis], Dict[str, float], Dict[str, float]]:
    """
    Build causal feature panel, run walk-forward out-of-sample validation,
    train final ensemble, and output per-ticker n+1 analyses + portfolio metrics.
    """
    panel_rows: List[Dict] = []
    latest_rows: Dict[str, Dict] = {}
    daily_sent_cache: Dict[str, Dict[str, Dict[str, float]]] = {}
    daily_tech_cache: Dict[str, List[Dict[str, float]]] = {}

    for asset in assets:
        bars = bars_by_ticker[asset.ticker]
        daily_sent = aggregate_daily_sentiment(asset, bars, social_posts, news_articles)
        daily_tech = compute_daily_technicals(bars)
        daily_sent_cache[asset.ticker] = daily_sent
        daily_tech_cache[asset.ticker] = daily_tech

        for i, bar in enumerate(bars):
            s_feat = daily_sent[bar.date_utc]
            t_feat = daily_tech[i]
            row = {
                "exchange": asset.exchange,
                "ticker": asset.ticker,
                "date": bar.date_utc,
                "close": bar.close,
                **{k: s_feat[k] for k in (
                    "social_sentiment",
                    "news_sentiment",
                    "composite_sentiment",
                    "retail_news_divergence",
                    "sentiment_velocity_3d",
                    "mention_zscore",
                    "engagement_log",
                    "has_signal",
                )},
                **t_feat,
            }
            if i < len(bars) - 1:
                next_close = bars[i + 1].close
                row["next_close"] = next_close
                row["target_ret_next"] = float(np.log(next_close / max(bar.close, 1e-8)))
                panel_rows.append(row)
            else:
                latest_rows[asset.ticker] = row

    panel_df = pd.DataFrame(panel_rows).sort_values(["date", "ticker"]).reset_index(drop=True)
    unique_dates = sorted(panel_df["date"].unique())

    # Expanding-window chronological walk-forward validation (strictly train < test_date)
    start_idx = max(5, int(len(unique_dates) * 0.45))
    oos_records: Dict[str, List[ValidationFoldResult]] = defaultdict(list)

    for test_date in unique_dates[start_idx:]:
        train_df = panel_df[panel_df["date"] < test_date]
        test_df = panel_df[panel_df["date"] == test_date]
        if len(train_df) < 25 or test_df.empty:
            continue

        # Give extra weight to rows that have observed social/news sentiment
        weights = np.where(train_df["has_signal"].values > 0.5, 2.0, 1.0)
        model = SentimentEnsembleModel()
        model.fit(train_df[FEATURE_COLS].values, train_df["target_ret_next"].values, sample_weight=weights)
        preds = model.predict(test_df[FEATURE_COLS].values)

        for (_, r), pred_ret in zip(test_df.iterrows(), preds):
            pred_next_close = float(r["close"] * np.exp(pred_ret))
            act_ret_pct = float((np.exp(r["target_ret_next"]) - 1.0) * 100.0)
            pred_ret_pct = float((np.exp(pred_ret) - 1.0) * 100.0)
            dir_ok = (pred_ret >= 0 and r["target_ret_next"] >= 0) or (
                pred_ret < 0 and r["target_ret_next"] < 0
            )
            oos_records[r["ticker"]].append(
                ValidationFoldResult(
                    date=str(r["date"]),
                    actual_close=round(float(r["close"]), 2),
                    actual_next_close=round(float(r["next_close"]), 2),
                    predicted_next_close=round(pred_next_close, 2),
                    actual_return_pct=round(act_ret_pct, 3),
                    predicted_return_pct=round(pred_ret_pct, 3),
                    direction_correct=bool(dir_ok),
                )
            )

    # Train final production model on all labeled historical observations for n+1 forecast
    final_weights = np.where(panel_df["has_signal"].values > 0.5, 2.0, 1.0)
    final_model = SentimentEnsembleModel()
    final_model.fit(
        panel_df[FEATURE_COLS].values, panel_df["target_ret_next"].values, sample_weight=final_weights
    )
    global_feat_imp = final_model.feature_importances()

    # Portfolio-wide OOS summary metrics
    all_oos = [pt for pts in oos_records.values() for pt in pts]
    if all_oos:
        act_arr = np.array([p.actual_return_pct for p in all_oos])
        pred_arr = np.array([p.predicted_return_pct for p in all_oos])
        port_hit = float(np.mean([p.direction_correct for p in all_oos]) * 100.0)
        port_rmse = float(np.sqrt(np.mean((act_arr - pred_arr) ** 2)))
        port_mae = float(np.mean(np.abs(act_arr - pred_arr)))
        ic_val = spearmanr(pred_arr, act_arr).statistic
        port_ic = float(0.0 if np.isnan(ic_val) else ic_val)
    else:
        port_hit, port_rmse, port_mae, port_ic = 50.0, 1.5, 1.1, 0.0

    # Assemble per-ticker analysis
    cutoff_recent = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    analyses: List[TickerAnalysis] = []

    for asset in assets:
        bars = bars_by_ticker[asset.ticker]
        latest = latest_rows[asset.ticker]
        sr = compute_support_resistance(bars)

        x_latest = np.array([[latest[c] for c in FEATURE_COLS]], dtype=float)
        pred_log_ret = float(final_model.predict(x_latest)[0])
        pred_ret_pct = round(float((np.exp(pred_log_ret) - 1.0) * 100.0), 2)
        current_price = float(bars[-1].close)
        pred_next_price = round(float(current_price * np.exp(pred_log_ret)), 2)

        # Recent 10-day social & news statistics
        recent_posts = [
            p for p in social_posts if p.ticker == asset.ticker and p.timestamp_utc >= cutoff_recent
        ]
        recent_news = [
            n for n in news_articles if n.ticker == asset.ticker and n.timestamp_utc >= cutoff_recent
        ]
        source_counts: Dict[str, int] = defaultdict(int)
        for p in recent_posts:
            source_counts[p.source] += 1

        # Top engaging posts & news for visual report
        top_posts = sorted(
            recent_posts,
            key=lambda p: p.likes + 2 * p.reposts + 0.05 * p.views,
            reverse=True,
        )[:3]
        top_posts_dict = [
            {
                "source": p.source,
                "timestamp_utc": p.timestamp_utc.strftime("%Y-%m-%d %H:%M UTC"),
                "text": p.text[:180],
                "likes": p.likes,
                "views": p.views,
                "sentiment": round(score_text_sentiment(p.text), 2),
                "url": p.url,
            }
            for p in top_posts
        ]
        top_news_dict = [
            {
                "title": n.title[:140],
                "source_domain": n.source_domain,
                "timestamp_utc": n.timestamp_utc.strftime("%Y-%m-%d"),
                "sentiment": round(score_text_sentiment(f"{n.title}. {n.text}"), 2),
                "url": n.url,
            }
            for n in sorted(recent_news, key=lambda x: x.timestamp_utc, reverse=True)[:3]
        ]

        # Per-ticker OOS validation summary
        t_oos = oos_records.get(asset.ticker, [])
        if t_oos:
            t_act = np.array([p.actual_return_pct for p in t_oos])
            t_pred = np.array([p.predicted_return_pct for p in t_oos])
            t_hit = round(float(np.mean([p.direction_correct for p in t_oos]) * 100.0), 1)
            t_rmse = round(float(np.sqrt(np.mean((t_act - t_pred) ** 2))), 2)
            t_mae = round(float(np.mean(np.abs(t_act - t_pred))), 2)
            ic_raw = spearmanr(t_pred, t_act).statistic
            t_ic = round(float(0.0 if np.isnan(ic_raw) else ic_raw), 3)
            strat_rets = np.where(t_pred >= 0, t_act, -t_act)
            t_strat_cum = round(float((np.prod(1.0 + strat_rets / 100.0) - 1.0) * 100.0), 2)
            strat_std = float(np.std(strat_rets))
            t_sharpe = round(
                float((np.mean(strat_rets) / strat_std) * np.sqrt(252)) if strat_std > 1e-6 else 0.0,
                2,
            )
            resid_std_pct = max(0.8, float(np.std(t_act - t_pred)))
        else:
            t_hit, t_rmse, t_mae, t_ic, t_strat_cum, t_sharpe = 50.0, 1.5, 1.1, 0.0, 0.0, 0.0
            resid_std_pct = 1.6

        # 80% prediction interval around predicted n+1 price
        band = 1.28 * (resid_std_pct / 100.0)
        pred_low = round(float(pred_next_price * (1.0 - band)), 2)
        pred_high = round(float(pred_next_price * (1.0 + band)), 2)

        # Average 10d sentiment metrics if latest bar had no posts (e.g. weekend/cutoff)
        recent_dates = [b.date_utc for b in bars[-lookback_days:]]
        d_map = daily_sent_cache[asset.ticker]
        social_10d = float(np.mean([d_map[d]["social_sentiment"] for d in recent_dates if d in d_map]))
        news_10d = float(np.mean([d_map[d]["news_sentiment"] for d in recent_dates if d in d_map]))
        comp_10d = float(latest["composite_sentiment"]) or float(
            np.mean([d_map[d]["composite_sentiment"] for d in recent_dates if d in d_map])
        )
        div_10d = round(social_10d - news_10d, 3)

        direction, position, pos_pct, sl, tp, rr = decide_direction_and_position(
            current_price=current_price,
            predicted_return_pct=pred_ret_pct,
            composite_sentiment=comp_10d,
            retail_news_divergence=div_10d,
            mention_zscore=float(latest["mention_zscore"]),
            rsi_14=float(latest["rsi_14"]),
            atr_14=float(latest["atr_14"]),
            sr=sr,
            oos_hit_rate_pct=t_hit,
        )

        rationale = build_agent_rationale(
            asset=asset,
            direction=direction,
            position=position,
            predicted_return_pct=pred_ret_pct,
            social_sentiment=social_10d,
            news_sentiment=news_10d,
            divergence=div_10d,
            mention_zscore=float(latest["mention_zscore"]),
            sr=sr,
            rsi_14=float(latest["rsi_14"]),
            oos_hit_rate_pct=t_hit,
        )

        analyses.append(
            TickerAnalysis(
                exchange=asset.exchange,
                ticker=asset.ticker,
                asset_name=asset.name,
                currency=asset.currency,
                current_price=round(current_price, 2),
                predicted_next_price=pred_next_price,
                predicted_return_pct=pred_ret_pct,
                pred_interval_low=pred_low,
                pred_interval_high=pred_high,
                social_mentions_10d=len(recent_posts),
                news_mentions_10d=len(recent_news),
                social_sentiment=round(social_10d, 3),
                news_sentiment=round(news_10d, 3),
                composite_sentiment=round(comp_10d, 3),
                sentiment_velocity_3d=round(float(latest["sentiment_velocity_3d"]), 3),
                retail_news_divergence=div_10d,
                mention_zscore=round(float(latest["mention_zscore"]), 2),
                direction=direction,
                position=position,
                position_size_pct=pos_pct,
                stop_loss=sl,
                take_profit=tp,
                risk_reward_ratio=rr,
                support_resistance=sr,
                rsi_14=round(float(latest["rsi_14"]), 1),
                atr_14=round(float(latest["atr_14"]), 2),
                volatility_10d_pct=round(float(latest["volatility_10d"] * 100.0), 2),
                oos_directional_accuracy_pct=t_hit,
                oos_rmse_pct=t_rmse,
                oos_mae_pct=t_mae,
                oos_ic_spearman=t_ic,
                oos_strategy_return_pct=t_strat_cum,
                oos_sharpe_ratio=t_sharpe,
                backtest_points=t_oos,
                source_breakdown=dict(source_counts),
                top_social_posts=top_posts_dict,
                top_news=top_news_dict,
                agent_rationale=rationale,
                feature_importances=global_feat_imp,
            )
        )

    portfolio_metrics = {
        "oos_observations": float(len(all_oos)),
        "oos_directional_accuracy_pct": round(port_hit, 2),
        "oos_rmse_pct": round(port_rmse, 3),
        "oos_mae_pct": round(port_mae, 3),
        "oos_ic_spearman": round(port_ic, 3),
        "avg_strategy_return_pct": round(float(np.mean([a.oos_strategy_return_pct for a in analyses])), 2),
        "avg_sharpe_ratio": round(float(np.mean([a.oos_sharpe_ratio for a in analyses])), 2),
    }

    return analyses, portfolio_metrics, global_feat_imp
