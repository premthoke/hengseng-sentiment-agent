"""CLI runner for the HengSeng & KRX Sentiment Price Prediction Agent."""

import argparse
import os
from pathlib import Path
from typing import Dict, List

from config.assets import ASSETS
from src.env_utils import load_env_file
from src.ingestion.apify_social import ApifySocialScraper
from src.ingestion.demo_generator import generate_demo_bundle
from src.ingestion.exa_news import ExaNewsClient
from src.ingestion.market_data import fetch_yahoo_ohlcv
from src.modeling.predictor import run_pipeline_modeling
from src.reporting.visual_report import generate_reports
from src.schemas import NewsArticle, PriceBar, SocialPost


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HengSeng & KRX Social Sentiment n+1 Price Prediction Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "live", "demo"],
        default="auto",
        help="'live' uses Apify + Exa + Yahoo Finance; 'demo' uses offline reproducible bundle; 'auto' picks live if API keys are set.",
    )
    parser.add_argument("--days", type=int, default=10, help="Lookback window in days (default: 10)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory to write HTML visual report, JSON, and CSV",
    )
    return parser.parse_args()


def _has_live_keys() -> bool:
    apify = os.environ.get("APIFY_API_TOKEN", "").strip()
    exa = os.environ.get("EXA_API_KEY", "").strip()
    return (
        bool(apify)
        and apify != "your_apify_api_token_here"
        and bool(exa)
        and exa != "your_exa_api_key_here"
    )


def main() -> int:
    load_env_file()
    args = parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "live" if _has_live_keys() else "demo"

    print(f"[Pipeline] Starting HengSeng Sentiment Agent (mode={mode}, lookback={args.days}d)")

    if mode == "live":
        bars_by_ticker: Dict[str, List[PriceBar]] = {}
        for asset in ASSETS:
            print(f"[Market] Fetching OHLCV bars for {asset.ticker}...")
            bars_by_ticker[asset.ticker] = fetch_yahoo_ohlcv(asset, range_str="3mo")

        print("[Apify] Scraping multi-source social sentiment across HKEX & KRX...")
        apify = ApifySocialScraper()
        social_posts: List[SocialPost] = apify.scrape_all(lookback_days=args.days)

        print("[Exa] Fetching recent asset news...")
        exa = ExaNewsClient()
        news_articles: List[NewsArticle] = exa.fetch_all(lookback_days=args.days)

        if not social_posts and not news_articles:
            raise RuntimeError(
                "Live mode returned 0 social posts and 0 news articles. Verify APIFY_API_TOKEN, EXA_API_KEY, and network access."
            )
    else:
        print("[Demo] Generating multilingual HKEX/KRX social, Exa-style news, and OHLCV dataset...")
        bars_by_ticker, social_posts, news_articles = generate_demo_bundle(
            trading_days=60, social_lookback_days=args.days
        )

    print(
        f"[Ingested] {len(ASSETS)} assets | {len(social_posts)} social posts | {len(news_articles)} news articles"
    )

    analyses, portfolio_metrics, feature_importances = run_pipeline_modeling(
        assets=ASSETS,
        bars_by_ticker=bars_by_ticker,
        social_posts=social_posts,
        news_articles=news_articles,
        lookback_days=args.days,
    )

    outputs = generate_reports(
        analyses=analyses,
        portfolio_metrics=portfolio_metrics,
        feature_importances=feature_importances,
        output_dir=args.output_dir,
        mode=mode,
    )

    print("\n=== n+1 Forecast Summary ===")
    for ex_code in ("HKEX", "KRX"):
        print(f"\n[{ex_code}]")
        ex_rows = sorted(
            [a for a in analyses if a.exchange == ex_code],
            key=lambda x: (x.social_mentions_10d, x.composite_sentiment),
            reverse=True,
        )
        for a in ex_rows:
            print(
                f"  {a.ticker:9s} | {a.asset_name:20s} | Cur={a.current_price:9.2f} -> "
                f"Pred={a.predicted_next_price:9.2f} ({a.predicted_return_pct:+.2f}%) | "
                f"Mentions={a.social_mentions_10d:3d} | Sent={a.composite_sentiment:+.2f} | "
                f"{a.direction:7s} | Pos={a.position:5s} ({a.position_size_pct:4.1f}%) | "
                f"S={a.support_resistance.nearest_support:.2f} R={a.support_resistance.nearest_resistance:.2f} | "
                f"OOS Hit={a.oos_directional_accuracy_pct:.1f}%"
            )

    print(
        f"\n[OOS Validation] Hit Rate={portfolio_metrics['oos_directional_accuracy_pct']}% | "
        f"RMSE={portfolio_metrics['oos_rmse_pct']}% | Spearman IC={portfolio_metrics['oos_ic_spearman']} | "
        f"Avg Sharpe={portfolio_metrics['avg_sharpe_ratio']}"
    )
    print(f"[Report] HTML: {outputs['html'].resolve()}")
    print(f"[Report] JSON: {outputs['json'].resolve()}")
    print(f"[Report] CSV:  {outputs['csv'].resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
