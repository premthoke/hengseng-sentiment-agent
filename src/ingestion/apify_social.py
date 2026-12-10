"""Apify-based multi-source social sentiment scraper for HKEX and KRX."""

import hashlib
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests

from config.assets import APIFY_ACTORS, ASSETS, AssetConfig
from src.env_utils import parse_to_utc
from src.schemas import SocialPost

_HTML_TAG_RE = re.compile(r"<[^>]+>")


class ApifySocialScraper:
    """
    Scrapes retail & community sentiment across HKEX and KRX using Apify actors.

    HKEX sources:
      1. AAStocks Commentary & News Board (apify~cheerio-scraper)
      2. ETNet Real-Time Stock Commentary & News (apify~cheerio-scraper)
      3. LIHKG Finance Channel (apify~web-scraper, best-effort)

    KRX sources:
      1. Naver Finance Stock Discussion Boards / 종목토론실 (apify~cheerio-scraper)
      2. Blind Verified Employee Community / 블라인드 (apify~cheerio-scraper)
    """

    BASE_URL = "https://api.apify.com/v2"

    def __init__(self, api_token: Optional[str] = None, timeout_sec: int = 120):
        self.api_token = api_token or os.environ.get("APIFY_API_TOKEN", "")
        self.timeout_sec = timeout_sec
        self.cheerio_actor = os.environ.get("APIFY_CHEERIO_ACTOR", APIFY_ACTORS["cheerio"])
        self.web_actor = os.environ.get("APIFY_WEB_ACTOR", APIFY_ACTORS["web"])
        self.session = requests.Session()

    def _run_actor_sync(self, actor_id: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Invoke an Apify actor synchronously using Bearer auth and return dataset items."""
        if not self.api_token or self.api_token == "your_apify_api_token_here":
            raise ValueError("APIFY_API_TOKEN is missing or placeholder.")

        url = f"{self.BASE_URL}/actors/{actor_id}/run-sync-get-dataset-items"
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        params = {"timeout": self.timeout_sec}
        resp = self.session.post(
            url, params=params, headers=headers, json=payload, timeout=self.timeout_sec + 20
        )
        if not resp.ok:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                err_msg = resp.text
            raise RuntimeError(f"Apify {actor_id} HTTP {resp.status_code}: {err_msg}")
        data = resp.json()
        return data if isinstance(data, list) else []

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", text or "")).strip()

    @staticmethod
    def _matches_asset(text: str, asset: AssetConfig) -> str:
        """Return matching cashtag/keyword if the post mentions the asset, else empty string."""
        lower = text.lower()
        for token in asset.cashtags + asset.keywords + [asset.ticker, asset.local_code]:
            if token.lower() in lower:
                return token
        return ""

    @staticmethod
    def _stable_id(source: str, ticker: str, text: str, ts_iso: str) -> str:
        raw = f"{source}|{ticker}|{ts_iso}|{text[:120]}"
        return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]

    def scrape_aastocks_etnet_batch(
        self, hk_assets: List[AssetConfig], cutoff_utc: datetime
    ) -> List[SocialPost]:
        """Scrape AAStocks & ETNet as two distinct HKEX sources in one batched Apify Cheerio run."""
        start_urls: List[Dict[str, Any]] = []
        for asset in hk_assets:
            code = asset.aastocks_code or asset.local_code.zfill(5)
            start_urls.append(
                {
                    "url": f"https://www.aastocks.com/en/stocks/analysis/stock-aafn/{code}/0/all/1",
                    "userData": {"ticker": asset.ticker, "portal": "AAStocks"},
                }
            )
            start_urls.append(
                {
                    "url": f"https://www.etnet.com.hk/www/eng/stocks/realtime/quote_news.php?code={int(code)}",
                    "userData": {"ticker": asset.ticker, "portal": "ETNet"},
                }
            )

        page_function = """
        async function pageFunction(context) {
            const { $, request } = context;
            const ud = request.userData || {};
            const rows = [];
            if (ud.portal === 'ETNet') {
                $('a[href*="quote_news_detail"]').each((_, el) => {
                    const text = $(el).text().replace(/\\s+/g, ' ').trim();
                    const rowText = $(el).closest('tr, li, div').text().replace(/\\s+/g, ' ').trim();
                    const dateMatch = rowText.match(/\\d{2}\\/\\d{2}\\/\\d{4}\\s+\\d{2}:\\d{2}|\\d{4}-\\d{2}-\\d{2}/);
                    const href = $(el).attr('href') || '';
                    let fullUrl = href;
                    if (!href.startsWith('http')) {
                        fullUrl = href.startsWith('/') ? ('https://www.etnet.com.hk' + href) : ('https://www.etnet.com.hk/www/eng/stocks/realtime/' + href);
                    }
                    if (text.length > 15) {
                        rows.push({
                            source: 'ETNet',
                            ticker: ud.ticker,
                            text,
                            timestamp: dateMatch ? dateMatch[0] : '',
                            likes: 2,
                            reposts: 0,
                            views: 250,
                            author_followers: 800,
                            url: fullUrl
                        });
                    }
                });
            } else {
                $('a[href*="stock-aafn-con"]').each((_, el) => {
                    const text = $(el).text().replace(/\\s+/g, ' ').trim();
                    const container = $(el).closest('div.newshead4, div, tr');
                    const dateText = container.parent().find('.newstime4').first().text().trim();
                    const dateMatch = dateText.match(/\\d{4}\\/\\d{2}\\/\\d{2}\\s+\\d{2}:\\d{2}/);
                    const href = $(el).attr('href') || '';
                    if (text.length > 15 && !text.startsWith('Remark:')) {
                        rows.push({
                            source: 'AAStocks',
                            ticker: ud.ticker,
                            text,
                            timestamp: dateMatch ? dateMatch[0] : '',
                            likes: 3,
                            reposts: 0,
                            views: 300,
                            author_followers: 900,
                            url: href.startsWith('http') ? href : ('https://www.aastocks.com' + href)
                        });
                    }
                });
            }
            return rows.slice(0, 25);
        }
        """
        payload = {
            "startUrls": start_urls,
            "pageFunction": page_function,
            "maxRequestsPerCrawl": len(start_urls) + 2,
        }
        items = self._run_actor_sync(self.cheerio_actor, payload)
        posts: List[SocialPost] = []
        for it in items:
            text = self._clean_text(it.get("text") or "")
            ticker = it.get("ticker") or ""
            source = it.get("source") or "AAStocks"
            if not text or not ticker:
                continue
            ts_raw = (it.get("timestamp") or "").strip()
            if len(ts_raw) >= 10 and ts_raw[2] == "/" and ts_raw[5] == "/":
                try:
                    dt_et = datetime.strptime(ts_raw[:16], "%d/%m/%Y %H:%M")
                    ts_raw = dt_et.strftime("%Y-%m-%d %H:%M")
                except ValueError:
                    pass
            ts = parse_to_utc(ts_raw, default_tz="Asia/Hong_Kong")
            if ts < cutoff_utc:
                continue
            posts.append(
                SocialPost(
                    exchange="HKEX",
                    ticker=ticker,
                    source=source,
                    post_id=self._stable_id(source, ticker, text, ts.isoformat()),
                    timestamp_utc=ts,
                    text=text,
                    likes=int(it.get("likes") or 0),
                    reposts=int(it.get("reposts") or 0),
                    views=int(it.get("views") or 0),
                    author_followers=int(it.get("author_followers") or 0),
                    matched_query=ticker,
                    url=it.get("url", ""),
                )
            )
        return posts

    def scrape_lihkg_web_batch(
        self, hk_assets: List[AssetConfig], cutoff_utc: datetime
    ) -> List[SocialPost]:
        """Best-effort scrape of LIHKG Finance Channel rendered via Apify Web Scraper."""
        start_urls = [
            {"url": "https://lihkg.com/category/15", "userData": {"query": "cat15"}}
        ]
        for asset in hk_assets:
            kw = asset.keywords[2] if len(asset.keywords) > 2 else asset.local_code.lstrip("0")
            start_urls.append(
                {
                    "url": f"https://lihkg.com/search?q={quote(kw)}",
                    "userData": {"ticker": asset.ticker, "query": kw},
                }
            )

        page_function = """
        async function pageFunction(context) {
            const { waitFor, request } = context;
            if (typeof waitFor === 'function') {
                await waitFor(3500);
            } else {
                await new Promise(r => setTimeout(r, 3500));
            }
            const ud = request.userData || {};
            const out = [];
            document.querySelectorAll('a[href*="/thread/"]').forEach(a => {
                const text = (a.innerText || '').replace(/\\s+/g, ' ').trim();
                if (text.length > 6 && text.length < 240) {
                    out.push({
                        text,
                        url: a.href,
                        hint_ticker: ud.ticker || '',
                        matched_query: ud.query || '',
                        timestamp: new Date().toISOString()
                    });
                }
            });
            return out.slice(0, 35);
        }
        """
        items = self._run_actor_sync(
            self.web_actor,
            {"startUrls": start_urls, "pageFunction": page_function, "maxRequestsPerCrawl": len(start_urls) + 1},
        )
        asset_map = {a.ticker: a for a in hk_assets}
        posts: List[SocialPost] = []
        for it in items:
            text = self._clean_text(it.get("text") or "")
            if not text:
                continue
            ts = parse_to_utc(it.get("timestamp"), default_tz="Asia/Hong_Kong")
            if ts < cutoff_utc:
                continue
            matched_assets = []
            for asset in hk_assets:
                m = self._matches_asset(text, asset)
                if m:
                    matched_assets.append((asset, m))
            if not matched_assets and it.get("hint_ticker") in asset_map:
                matched_assets.append((asset_map[it["hint_ticker"]], it.get("matched_query", "")))
            for asset, matched in matched_assets:
                posts.append(
                    SocialPost(
                        exchange="HKEX",
                        ticker=asset.ticker,
                        source="LIHKG",
                        post_id=self._stable_id("LIHKG", asset.ticker, text, ts.isoformat()),
                        timestamp_utc=ts,
                        text=text,
                        likes=5,
                        reposts=2,
                        views=120,
                        author_followers=250,
                        matched_query=matched,
                        url=it.get("url", ""),
                    )
                )
        return posts

    def scrape_naver_finance_batch(
        self, kr_assets: List[AssetConfig], cutoff_utc: datetime
    ) -> List[SocialPost]:
        """Scrape Naver Finance 종목토론실 API across all KRX tickers in one Apify Cheerio run."""
        start_urls = [
            {
                "url": f"https://m.stock.naver.com/front-api/discussion/list?discussionType=domesticStock&itemCode={a.naver_code or a.local_code}&pageSize=30",
                "userData": {"ticker": a.ticker, "code": a.naver_code or a.local_code},
            }
            for a in kr_assets
        ]
        page_function = """
        async function pageFunction(context) {
            const { json, body, request } = context;
            let parsed = json;
            if (!parsed && body) {
                try { parsed = JSON.parse(body.toString()); } catch (e) { return []; }
            }
            const posts = (parsed && parsed.result && parsed.result.posts) || [];
            const ud = request.userData || {};
            return posts.map(p => ({
                ticker: ud.ticker,
                code: ud.code,
                post_id: String(p.id || ''),
                text: (String(p.title || '') + ' ' + String(p.contentSwReplaced || '')).trim(),
                timestamp: String(p.writtenAt || ''),
                likes: Number(p.recommendCount || 0),
                reposts: Number(p.notRecommendCount || 0),
                views: Number(p.viewCount || 0),
                author_followers: p.isHolderVerified ? 800 : 120,
                url: 'https://finance.naver.com/item/board_read.naver?code=' + ud.code + '&nid=' + String(p.id || '')
            }));
        }
        """
        payload = {
            "startUrls": start_urls,
            "pageFunction": page_function,
            "maxRequestsPerCrawl": len(start_urls) + 2,
            "additionalMimeTypes": ["application/json"],
        }
        items = self._run_actor_sync(self.cheerio_actor, payload)
        posts: List[SocialPost] = []
        for it in items:
            text = self._clean_text(it.get("text") or "")
            ticker = it.get("ticker") or ""
            if not text or not ticker:
                continue
            ts = parse_to_utc(it.get("timestamp"), default_tz="Asia/Seoul")
            if ts < cutoff_utc:
                continue
            posts.append(
                SocialPost(
                    exchange="KRX",
                    ticker=ticker,
                    source="Naver_Finance",
                    post_id=str(
                        it.get("post_id")
                        or self._stable_id("Naver_Finance", ticker, text, ts.isoformat())
                    ),
                    timestamp_utc=ts,
                    text=text,
                    likes=int(it.get("likes") or 0),
                    reposts=int(it.get("reposts") or 0),
                    views=int(it.get("views") or 0),
                    author_followers=int(it.get("author_followers") or 0),
                    matched_query=it.get("code", ticker),
                    url=it.get("url", ""),
                )
            )
        return posts

    def scrape_blind_batch(
        self, kr_assets: List[AssetConfig], cutoff_utc: datetime
    ) -> List[SocialPost]:
        """Scrape Blind (블라인드) verified Korean employee posts via Apify Cheerio Scraper."""
        start_urls = [
            {
                "url": f"https://www.teamblind.com/kr/search/{quote(a.keywords[2] if len(a.keywords) > 2 else a.name)}",
                "userData": {
                    "ticker": a.ticker,
                    "query": a.keywords[2] if len(a.keywords) > 2 else a.name,
                },
            }
            for a in kr_assets
        ]
        page_function = """
        async function pageFunction(context) {
            const { $, request } = context;
            const ud = request.userData || {};
            const out = [];
            $('.article-list-pre').each((_, el) => {
                const titleEl = $(el).find('.tit h3 a').first();
                const title = titleEl.text().replace(/\\s+/g, ' ').trim();
                const body = $(el).find('.tit p.pre-txt a').first().text().replace(/\\s+/g, ' ').trim();
                const href = titleEl.attr('href') || '';
                const viewsTxt = $(el).find('.wrap-info .pv').text().replace(/[^0-9]/g, '');
                const likesTxt = $(el).find('.wrap-info .like').text().replace(/[^0-9]/g, '');
                const cmtTxt = $(el).find('.wrap-info .cmt').text().replace(/[^0-9]/g, '');
                const pastTxt = $(el).find('.info_fnc .past').clone().children().remove().end().text().trim();
                if (title) {
                    out.push({
                        ticker: ud.ticker,
                        query: ud.query,
                        text: (title + ' - ' + body).slice(0, 320),
                        timestamp: pastTxt,
                        likes: parseInt(likesTxt, 10) || 0,
                        reposts: parseInt(cmtTxt, 10) || 0,
                        views: parseInt(viewsTxt, 10) || 0,
                        author_followers: 600,
                        url: href.startsWith('http') ? href : ('https://www.teamblind.com' + href)
                    });
                }
            });
            return out.slice(0, 25);
        }
        """
        payload = {
            "startUrls": start_urls,
            "pageFunction": page_function,
            "maxRequestsPerCrawl": len(start_urls) + 2,
        }
        items = self._run_actor_sync(self.cheerio_actor, payload)
        posts: List[SocialPost] = []
        for it in items:
            text = self._clean_text(it.get("text") or "")
            ticker = it.get("ticker") or ""
            if not text or not ticker:
                continue
            ts = parse_to_utc(it.get("timestamp"), default_tz="Asia/Seoul")
            if ts < cutoff_utc:
                continue
            posts.append(
                SocialPost(
                    exchange="KRX",
                    ticker=ticker,
                    source="Blind",
                    post_id=self._stable_id("Blind", ticker, text, ts.isoformat()),
                    timestamp_utc=ts,
                    text=text,
                    likes=int(it.get("likes") or 0),
                    reposts=int(it.get("reposts") or 0),
                    views=int(it.get("views") or 0),
                    author_followers=int(it.get("author_followers") or 0),
                    matched_query=it.get("query", ticker),
                    url=it.get("url", ""),
                )
            )
        return posts

    def scrape_all(self, lookback_days: int = 10) -> List[SocialPost]:
        """Run batched Apify scraping across HKEX (AAStocks, ETNet, LIHKG) and KRX (Naver, Blind)."""
        cutoff_utc = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        all_posts: List[SocialPost] = []

        hk_assets = [a for a in ASSETS if a.exchange == "HKEX"]
        kr_assets = [a for a in ASSETS if a.exchange == "KRX"]

        for label, fn, group in (
            ("HKEX AAStocks & ETNet", self.scrape_aastocks_etnet_batch, hk_assets),
            ("HKEX LIHKG Web", self.scrape_lihkg_web_batch, hk_assets),
            ("KRX Naver Finance", self.scrape_naver_finance_batch, kr_assets),
            ("KRX Blind", self.scrape_blind_batch, kr_assets),
        ):
            try:
                batch_posts = fn(group, cutoff_utc)
                print(f"[Apify] {label}: {len(batch_posts)} posts")
                all_posts.extend(batch_posts)
            except Exception as exc:
                print(f"[Apify WARN] {label}: {exc}")

        # Deduplicate by (source, ticker, post_id)
        seen = set()
        deduped: List[SocialPost] = []
        for p in all_posts:
            key = (p.source, p.ticker, p.post_id)
            if key not in seen:
                seen.add(key)
                deduped.append(p)
        return deduped
