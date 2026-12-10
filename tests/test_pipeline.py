"""Unit and integration tests for HengSeng Sentiment Price Prediction Agent."""

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from config.assets import ASSETS, EXCHANGES
from src.analysis.sentiment import score_text_sentiment
from src.analysis.technicals import compute_support_resistance
from src.env_utils import align_post_to_trading_date, parse_to_utc
from src.ingestion.demo_generator import generate_demo_bundle
from src.modeling.predictor import run_pipeline_modeling
from src.reporting.visual_report import generate_reports


class TestHengSengPipeline(unittest.TestCase):
    def test_universe_has_5_assets_and_2_plus_sources_per_exchange(self):
        for ex in ("HKEX", "KRX"):
            ex_assets = [a for a in ASSETS if a.exchange == ex]
            self.assertEqual(len(ex_assets), 5)
            self.assertGreaterEqual(len(EXCHANGES[ex].social_sources), 2)

    def test_causal_utc_and_after_close_rollover(self):
        # 2026-12-08 16:15 HKT == 08:15 UTC -> after 16:00 HKT close -> rolls to 2026-12-09
        utc_after_close = parse_to_utc("2026-12-08 16:15", default_tz="Asia/Hong_Kong")
        self.assertEqual(utc_after_close.tzinfo, timezone.utc)
        aligned_after = align_post_to_trading_date(
            utc_after_close, "Asia/Hong_Kong", 16, 0
        )
        self.assertEqual(aligned_after, "2026-12-09")

        # Korean relative timestamps from Blind
        ts_yday = parse_to_utc("어제", default_tz="Asia/Seoul")
        self.assertEqual(ts_yday.tzinfo, timezone.utc)
        ts_hrs = parse_to_utc("3시간", default_tz="Asia/Seoul")
        self.assertGreater(ts_hrs, ts_yday)

        # 2026-12-08 14:30 KST == 05:30 UTC -> before 15:30 KST close -> stays 2026-12-08
        utc_before_close = parse_to_utc("2026-12-08 14:30", default_tz="Asia/Seoul")
        aligned_before = align_post_to_trading_date(
            utc_before_close, "Asia/Seoul", 15, 30
        )
        self.assertEqual(aligned_before, "2026-12-08")

    def test_multilingual_sentiment_scoring(self):
        self.assertGreater(score_text_sentiment("Tencent 業績勝預期，突破阻力位爆升買入"), 0.3)
        self.assertLess(score_text_sentiment("跌穿支持位散水，小心蟹貨止蝕"), -0.3)
        self.assertGreater(score_text_sentiment("삼성전자 외국인 쌍끌이 매수 떡상 가즈아"), 0.3)
        self.assertLess(score_text_sentiment("외인 매도 폭탄 지지선 이탈 떡락 손절"), -0.3)
        self.assertLess(score_text_sentiment("This is not bullish at all, weak outlook"), 0.0)

    def test_support_resistance_ordering(self):
        bars, _, _ = generate_demo_bundle(trading_days=40, social_lookback_days=10)
        sample_bars = bars["0700.HK"]
        current = sample_bars[-1].close
        sr = compute_support_resistance(sample_bars)
        self.assertTrue(all(s < current for s in sr.support_levels))
        self.assertTrue(all(r > current for r in sr.resistance_levels))
        self.assertLess(sr.nearest_support, current)
        self.assertGreater(sr.nearest_resistance, current)

    def test_end_to_end_demo_modeling_and_report(self):
        bars, social, news = generate_demo_bundle(trading_days=50, social_lookback_days=10)
        analyses, metrics, feat_imp = run_pipeline_modeling(
            assets=ASSETS,
            bars_by_ticker=bars,
            social_posts=social,
            news_articles=news,
            lookback_days=10,
        )
        self.assertEqual(len(analyses), 10)
        self.assertGreater(metrics["oos_observations"], 50)
        self.assertTrue(all(a.predicted_next_price > 0 for a in analyses))
        self.assertTrue(all(a.social_mentions_10d > 0 for a in analyses))
        self.assertTrue(all(a.news_mentions_10d > 0 for a in analyses))
        self.assertTrue(all(len(a.source_breakdown) >= 2 for a in analyses))
        self.assertAlmostEqual(sum(feat_imp.values()), 100.0, delta=0.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = generate_reports(
                analyses=analyses,
                portfolio_metrics=metrics,
                feature_importances=feat_imp,
                output_dir=Path(tmpdir),
                mode="demo",
            )
            self.assertTrue(out["html"].exists())
            self.assertTrue(out["json"].exists())
            self.assertTrue(out["csv"].exists())
            html_txt = out["html"].read_text(encoding="utf-8")
            self.assertIn("0700.HK", html_txt)
            self.assertIn("005930.KS", html_txt)


if __name__ == "__main__":
    unittest.main()
