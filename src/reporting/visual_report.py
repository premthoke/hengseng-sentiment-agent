"""Generate publication-grade visual HTML report, charts, JSON, and CSV outputs."""

import base64
import csv
import io
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jinja2 import Template

from config.assets import EXCHANGES
from src.schemas import TickerAnalysis

# Clean dark institutional palette
_BG = "#0f172a"
_PANEL = "#1e293b"
_TEXT = "#e2e8f0"
_MUTED = "#94a3b8"
_GREEN = "#22c55e"
_RED = "#ef4444"
_AMBER = "#f59e0b"
_BLUE = "#38bdf8"


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _build_ranking_chart(analyses: List[TickerAnalysis]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=_BG)
    for ax, ex_code in zip(axes, ("HKEX", "KRX")):
        ax.set_facecolor(_PANEL)
        subset = sorted(
            [a for a in analyses if a.exchange == ex_code],
            key=lambda x: (x.composite_sentiment, x.social_mentions_10d),
        )
        labels = [f"{a.ticker}\n({a.asset_name.split()[0]})" for a in subset]
        scores = [a.composite_sentiment for a in subset]
        colors = [
            _GREEN if a.direction == "BULLISH" else (_RED if a.direction == "BEARISH" else _AMBER)
            for a in subset
        ]
        y_pos = np.arange(len(subset))
        bars = ax.barh(y_pos, scores, color=colors, height=0.58, alpha=0.92)
        ax.axvline(0.0, color=_MUTED, linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, color=_TEXT, fontsize=9)
        ax.set_xlim(-1.05, 1.05)
        ax.set_title(f"{ex_code} — Sentiment Score, Mentions & n+1 Forecast", color=_TEXT, fontsize=11, pad=10)
        ax.set_xlabel("Composite Sentiment [-1, +1]", color=_MUTED, fontsize=9)
        ax.tick_params(colors=_MUTED)
        for spine in ax.spines.values():
            spine.set_color("#334155")

        for bar, a in zip(bars, subset):
            x_val = bar.get_width()
            offset = 0.04 if x_val >= 0 else -0.04
            ha = "left" if x_val >= 0 else "right"
            ax.text(
                x_val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{a.social_mentions_10d} posts | {a.predicted_return_pct:+.2f}%",
                va="center",
                ha=ha,
                color=_TEXT,
                fontsize=8,
                fontweight="bold",
            )
    fig.tight_layout(pad=2.0)
    return _fig_to_base64(fig)


def _build_oos_validation_chart(analyses: List[TickerAnalysis], portfolio_metrics: Dict[str, float]) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=_BG)

    all_pts = [pt for a in analyses for pt in a.backtest_points]
    ax1.set_facecolor(_PANEL)
    ax2.set_facecolor(_PANEL)

    if all_pts:
        pred = np.array([p.predicted_return_pct for p in all_pts])
        act = np.array([p.actual_return_pct for p in all_pts])
        hits = np.array([p.direction_correct for p in all_pts])

        ax1.scatter(pred[hits], act[hits], color=_GREEN, alpha=0.72, s=26, label="Direction Hit")
        ax1.scatter(pred[~hits], act[~hits], color=_RED, alpha=0.62, s=26, label="Direction Miss")
        if len(pred) >= 2 and np.std(pred) > 1e-6:
            slope, intercept = np.polyfit(pred, act, 1)
            xs = np.linspace(pred.min(), pred.max(), 50)
            ax1.plot(xs, slope * xs + intercept, color=_BLUE, linewidth=1.8, label="OOS Fit")
        ax1.axhline(0, color=_MUTED, linestyle=":", linewidth=0.9)
        ax1.axvline(0, color=_MUTED, linestyle=":", linewidth=0.9)
        ax1.legend(facecolor=_BG, edgecolor="#334155", labelcolor=_TEXT, fontsize=8)

        # Build daily equal-weight OOS strategy equity curve vs buy-and-hold
        by_date: Dict[str, List] = {}
        for p in all_pts:
            by_date.setdefault(p.date, []).append(p)
        dates = sorted(by_date)
        strat_eq = [100.0]
        bh_eq = [100.0]
        for d in dates:
            pts = by_date[d]
            day_bh = np.mean([p.actual_return_pct / 100.0 for p in pts])
            day_strat = np.mean(
                [
                    (p.actual_return_pct if p.predicted_return_pct >= 0 else -p.actual_return_pct) / 100.0
                    for p in pts
                ]
            )
            bh_eq.append(bh_eq[-1] * (1.0 + day_bh))
            strat_eq.append(strat_eq[-1] * (1.0 + day_strat))

        ax2.plot(strat_eq, color=_GREEN, linewidth=2.2, label="Sentiment Agent L/S (OOS)")
        ax2.plot(bh_eq, color=_BLUE, linewidth=1.6, linestyle="--", label="Equal-Weight Buy & Hold")
        ax2.legend(facecolor=_BG, edgecolor="#334155", labelcolor=_TEXT, fontsize=8)

    ax1.set_title(
        f"Walk-Forward OOS Predictions (Hit={portfolio_metrics['oos_directional_accuracy_pct']}%, IC={portfolio_metrics['oos_ic_spearman']})",
        color=_TEXT,
        fontsize=10.5,
    )
    ax1.set_xlabel("Predicted n+1 Return (%)", color=_MUTED, fontsize=9)
    ax1.set_ylabel("Actual n+1 Return (%)", color=_MUTED, fontsize=9)

    ax2.set_title("Cumulative Walk-Forward Strategy Equity (Base=100)", color=_TEXT, fontsize=10.5)
    ax2.set_xlabel("OOS Trading Days", color=_MUTED, fontsize=9)
    ax2.set_ylabel("Portfolio Equity", color=_MUTED, fontsize=9)

    for ax in (ax1, ax2):
        ax.tick_params(colors=_MUTED)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.tight_layout(pad=2.0)
    return _fig_to_base64(fig)


def _build_features_and_divergence_chart(
    analyses: List[TickerAnalysis], feature_importances: Dict[str, float]
) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.4), facecolor=_BG)
    ax1.set_facecolor(_PANEL)
    ax2.set_facecolor(_PANEL)

    top_feats = list(feature_importances.items())[:10][::-1]
    names = [k for k, _ in top_feats]
    vals = [v for _, v in top_feats]
    ax1.barh(names, vals, color=_BLUE, alpha=0.9)
    ax1.set_title("Ensemble Feature Importance (%)", color=_TEXT, fontsize=10.5)
    ax1.set_xlabel("Relative Contribution (%)", color=_MUTED, fontsize=9)

    for a in analyses:
        c = _GREEN if a.exchange == "HKEX" else _AMBER
        ax2.scatter(a.news_sentiment, a.social_sentiment, color=c, s=75, alpha=0.9)
        ax2.text(
            a.news_sentiment + 0.02,
            a.social_sentiment + 0.02,
            a.ticker.split(".")[0],
            color=_TEXT,
            fontsize=8,
        )
    ax2.axhline(0, color=_MUTED, linestyle="--", linewidth=0.9)
    ax2.axvline(0, color=_MUTED, linestyle="--", linewidth=0.9)
    ax2.plot([-1, 1], [-1, 1], color="#475569", linestyle=":", linewidth=1.0)
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_ylim(-1.0, 1.0)
    ax2.set_title("Retail Social vs. Exa News Sentiment (Green=HKEX, Amber=KRX)", color=_TEXT, fontsize=10.5)
    ax2.set_xlabel("Exa News Sentiment", color=_MUTED, fontsize=9)
    ax2.set_ylabel("Apify Social Sentiment", color=_MUTED, fontsize=9)

    for ax in (ax1, ax2):
        ax.tick_params(colors=_MUTED, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.tight_layout(pad=2.0)
    return _fig_to_base64(fig)


_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HengSeng & KRX Sentiment Price Prediction Report</title>
<style>
  body { font-family: 'Segoe UI', Inter, system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; line-height: 1.5; }
  .container { max-width: 1380px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 24px; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 1.8rem; color: #f8fafc; }
  .subtitle { color: #94a3b8; font-size: 0.92rem; margin-top: 4px; }
  .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.03em; }
  .BULLISH, .LONG, .PASS { background: rgba(34, 197, 94, 0.16); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }
  .BEARISH, .SHORT, .MISS { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }
  .NEUTRAL, .FLAT { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 26px; }
  .kpi { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; }
  .kpi-label { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 1.5rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }
  .section { margin-bottom: 32px; }
  .section h2 { font-size: 1.25rem; color: #38bdf8; border-left: 4px solid #38bdf8; padding-left: 10px; margin-bottom: 14px; }
  .chart-box { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px; margin-bottom: 18px; }
  .chart-box img { width: 100%; height: auto; display: block; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; font-size: 0.86rem; border: 1px solid #334155; }
  th, td { padding: 10px 11px; text-align: left; border-bottom: 1px solid #334155; vertical-align: middle; }
  th { background: #0b1220; color: #94a3b8; font-weight: 600; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }
  tr:hover { background: rgba(56, 189, 248, 0.06); }
  .pos { color: #4ade80; font-weight: 600; }
  .neg { color: #f87171; font-weight: 600; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
  .card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .card-title { font-size: 1.05rem; font-weight: 700; }
  .meta-row { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.82rem; color: #cbd5e1; margin-bottom: 10px; }
  .rationale { background: #0f172a; border-left: 3px solid #38bdf8; padding: 9px 12px; border-radius: 6px; font-size: 0.84rem; color: #cbd5e1; margin-bottom: 10px; }
  .evidence { font-size: 0.8rem; color: #94a3b8; }
  .evidence ul { margin: 4px 0 0 18px; padding: 0; }
  .evidence li { margin-bottom: 4px; }
  a { color: #38bdf8; text-decoration: none; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>HengSeng &amp; KRX Sentiment Price Prediction Agent</h1>
      <div class="subtitle">Mode: <strong>{{ mode|upper }}</strong> | Generated: {{ generated_at }} | Sources: Apify (LIHKG, AAStocks/ETNet, Naver Finance, Daum Finance, Telegram) + Exa.ai News</div>
    </div>
    <div class="subtitle">Model: Causal Ridge + GradientBoosting Walk-Forward Ensemble</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Tracked Assets</div><div class="kpi-val">{{ analyses|length }} (5 HKEX / 5 KRX)</div></div>
    <div class="kpi"><div class="kpi-label">10D Social Posts</div><div class="kpi-val">{{ total_social }}</div></div>
    <div class="kpi"><div class="kpi-label">10D Exa News Items</div><div class="kpi-val">{{ total_news }}</div></div>
    <div class="kpi"><div class="kpi-label">OOS Directional Hit Rate</div><div class="kpi-val">{{ portfolio.oos_directional_accuracy_pct }}%</div></div>
    <div class="kpi"><div class="kpi-label">OOS Spearman IC</div><div class="kpi-val">{{ portfolio.oos_ic_spearman }}</div></div>
    <div class="kpi"><div class="kpi-label">Avg OOS L/S Sharpe</div><div class="kpi-val">{{ portfolio.avg_sharpe_ratio }}</div></div>
  </div>

  <div class="section">
    <h2>Visual Ranking &amp; Sentiment Landscape</h2>
    <div class="chart-box"><img src="data:image/png;base64,{{ ranking_chart }}" alt="Exchange Sentiment Ranking" /></div>
    <div class="chart-box"><img src="data:image/png;base64,{{ oos_chart }}" alt="Out-of-Sample Validation" /></div>
    <div class="chart-box"><img src="data:image/png;base64,{{ feat_chart }}" alt="Feature Importance and Divergence" /></div>
  </div>

  {% for ex_code, rows in exchange_groups %}
  <div class="section">
    <h2>{{ ex_code }} Leaderboard (Sorted by Social Mentions &amp; Composite Sentiment)</h2>
    <table>
      <thead>
        <tr>
          <th>Ticker</th>
          <th>Asset</th>
          <th>Current Price</th>
          <th>Pred n+1 (80% CI)</th>
          <th>Pred %</th>
          <th>10D Mentions</th>
          <th>Social / News Sent.</th>
          <th>Direction</th>
          <th>Position (Size)</th>
          <th>Support / Resistance</th>
          <th>SL / TP (R:R)</th>
          <th>OOS Hit / Sharpe</th>
        </tr>
      </thead>
      <tbody>
        {% for a in rows %}
        <tr>
          <td><strong>{{ a.ticker }}</strong></td>
          <td>{{ a.asset_name }}</td>
          <td>{{ "{:,.2f}".format(a.current_price) }} {{ a.currency }}</td>
          <td><strong>{{ "{:,.2f}".format(a.predicted_next_price) }}</strong><br><span style="color:#94a3b8;font-size:0.76rem">[{{ "{:,.2f}".format(a.pred_interval_low) }} – {{ "{:,.2f}".format(a.pred_interval_high) }}]</span></td>
          <td class="{{ 'pos' if a.predicted_return_pct >= 0 else 'neg' }}">{{ "%+.2f"|format(a.predicted_return_pct) }}%</td>
          <td><strong>{{ a.social_mentions_10d }}</strong><br><span style="color:#94a3b8;font-size:0.75rem">z={{ "%+.2f"|format(a.mention_zscore) }}</span></td>
          <td>{{ "%+.2f"|format(a.social_sentiment) }} / {{ "%+.2f"|format(a.news_sentiment) }}<br><span style="color:#94a3b8;font-size:0.75rem">comp {{ "%+.2f"|format(a.composite_sentiment) }}</span></td>
          <td><span class="badge {{ a.direction }}">{{ a.direction }}</span></td>
          <td><span class="badge {{ a.position }}">{{ a.position }}</span> {{ a.position_size_pct }}%</td>
          <td>S: {{ a.support_resistance.support_levels|join(', ') }}<br>R: {{ a.support_resistance.resistance_levels|join(', ') }}</td>
          <td>{{ "{:,.2f}".format(a.stop_loss) }} / {{ "{:,.2f}".format(a.take_profit) }}<br><span style="color:#94a3b8;font-size:0.75rem">{{ a.risk_reward_ratio }}x</span></td>
          <td>{{ a.oos_directional_accuracy_pct }}% / {{ a.oos_sharpe_ratio }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
  {% endfor %}

  <div class="section">
    <h2>Agent Deep-Dive &amp; Social/Exa Evidence</h2>
    <div class="cards">
      {% for a in analyses %}
      <div class="card">
        <div class="card-head">
          <div class="card-title">{{ a.ticker }} — {{ a.asset_name }} ({{ a.exchange }})</div>
          <div><span class="badge {{ a.direction }}">{{ a.direction }}</span> <span class="badge {{ a.position }}">{{ a.position }} {{ a.position_size_pct }}%</span></div>
        </div>
        <div class="meta-row">
          <span>Price: <strong>{{ "{:,.2f}".format(a.current_price) }}</strong> → n+1: <strong>{{ "{:,.2f}".format(a.predicted_next_price) }}</strong> ({{ "%+.2f"|format(a.predicted_return_pct) }}%)</span>
          <span>RSI(14): <strong>{{ a.rsi_14 }}</strong></span>
          <span>Divergence: <strong>{{ "%+.2f"|format(a.retail_news_divergence) }}</strong></span>
        </div>
        <div class="rationale">{{ a.agent_rationale }}</div>
        <div class="evidence">
          <strong>Sources:</strong> {{ a.source_breakdown }}
          {% if a.top_social_posts %}
          <ul>
            {% for p in a.top_social_posts[:2] %}
            <li>[{{ p.source }} | sent {{ "%+.2f"|format(p.sentiment) }} | ❤️{{ p.likes }}] {{ p.text }}</li>
            {% endfor %}
          </ul>
          {% endif %}
          {% if a.top_news %}
          <ul>
            {% for n in a.top_news[:2] %}
            <li>[Exa: {{ n.source_domain }} | sent {{ "%+.2f"|format(n.sentiment) }}] {{ n.title }}</li>
            {% endfor %}
          </ul>
          {% endif %}
        </div>
      </div>
      {% endfor %}
    </div>
  </div>

  <div class="section">
    <h2>Out-of-Sample Walk-Forward Verification Sample (Check Results)</h2>
    <table>
      <thead>
        <tr>
          <th>Date (t)</th>
          <th>Ticker</th>
          <th>Close(t)</th>
          <th>Actual Close(t+1)</th>
          <th>Pred Close(t+1)</th>
          <th>Actual %</th>
          <th>Pred %</th>
          <th>Direction</th>
        </tr>
      </thead>
      <tbody>
        {% for row in oos_sample %}
        <tr>
          <td>{{ row.date }}</td>
          <td><strong>{{ row.ticker }}</strong></td>
          <td>{{ "{:,.2f}".format(row.actual_close) }}</td>
          <td>{{ "{:,.2f}".format(row.actual_next_close) }}</td>
          <td>{{ "{:,.2f}".format(row.predicted_next_close) }}</td>
          <td class="{{ 'pos' if row.actual_return_pct >= 0 else 'neg' }}">{{ "%+.2f"|format(row.actual_return_pct) }}%</td>
          <td class="{{ 'pos' if row.predicted_return_pct >= 0 else 'neg' }}">{{ "%+.2f"|format(row.predicted_return_pct) }}%</td>
          <td><span class="badge {{ 'PASS' if row.direction_correct else 'MISS' }}">{{ 'PASS' if row.direction_correct else 'MISS' }}</span></td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
)


def generate_reports(
    analyses: List[TickerAnalysis],
    portfolio_metrics: Dict[str, float],
    feature_importances: Dict[str, float],
    output_dir: Path,
    mode: str,
) -> Dict[str, Path]:
    """Write HTML visual dashboard, JSON payload, and CSV summary into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Sort each exchange by social mentions + composite sentiment score
    exchange_groups = []
    for ex_code in EXCHANGES:
        ex_rows = [a for a in analyses if a.exchange == ex_code]
        ex_rows.sort(key=lambda x: (x.social_mentions_10d, x.composite_sentiment), reverse=True)
        exchange_groups.append((ex_code, ex_rows))

    ranking_chart = _build_ranking_chart(analyses)
    oos_chart = _build_oos_validation_chart(analyses, portfolio_metrics)
    feat_chart = _build_features_and_divergence_chart(analyses, feature_importances)

    # Latest 20 OOS predictions across tickers to inspect actual vs predicted
    oos_sample = []
    for a in analyses:
        for pt in a.backtest_points[-2:]:
            oos_sample.append(
                {
                    "ticker": a.ticker,
                    "date": pt.date,
                    "actual_close": pt.actual_close,
                    "actual_next_close": pt.actual_next_close,
                    "predicted_next_close": pt.predicted_next_close,
                    "actual_return_pct": pt.actual_return_pct,
                    "predicted_return_pct": pt.predicted_return_pct,
                    "direction_correct": pt.direction_correct,
                }
            )
    oos_sample.sort(key=lambda r: (r["date"], r["ticker"]), reverse=True)

    html_content = _HTML_TEMPLATE.render(
        mode=mode,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        analyses=analyses,
        exchange_groups=exchange_groups,
        portfolio=portfolio_metrics,
        total_social=sum(a.social_mentions_10d for a in analyses),
        total_news=sum(a.news_mentions_10d for a in analyses),
        ranking_chart=ranking_chart,
        oos_chart=oos_chart,
        feat_chart=feat_chart,
        oos_sample=oos_sample[:20],
    )

    html_path = output_dir / "hengseng_sentiment_report.html"
    html_path.write_text(html_content, encoding="utf-8")

    # JSON output
    json_path = output_dir / "predictions.json"
    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "portfolio_metrics": portfolio_metrics,
        "feature_importances": feature_importances,
        "tickers": [asdict(a) for a in analyses],
    }
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # CSV summary
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "exchange",
                "ticker",
                "asset_name",
                "current_price",
                "predicted_next_price",
                "predicted_return_pct",
                "social_mentions_10d",
                "news_mentions_10d",
                "social_sentiment",
                "news_sentiment",
                "composite_sentiment",
                "direction",
                "position",
                "position_size_pct",
                "nearest_support",
                "nearest_resistance",
                "stop_loss",
                "take_profit",
                "oos_directional_accuracy_pct",
                "oos_sharpe_ratio",
            ]
        )
        for _, ex_rows in exchange_groups:
            for a in ex_rows:
                writer.writerow(
                    [
                        a.exchange,
                        a.ticker,
                        a.asset_name,
                        a.current_price,
                        a.predicted_next_price,
                        a.predicted_return_pct,
                        a.social_mentions_10d,
                        a.news_mentions_10d,
                        a.social_sentiment,
                        a.news_sentiment,
                        a.composite_sentiment,
                        a.direction,
                        a.position,
                        a.position_size_pct,
                        a.support_resistance.nearest_support,
                        a.support_resistance.nearest_resistance,
                        a.stop_loss,
                        a.take_profit,
                        a.oos_directional_accuracy_pct,
                        a.oos_sharpe_ratio,
                    ]
                )

    return {"html": html_path, "json": json_path, "csv": csv_path}
