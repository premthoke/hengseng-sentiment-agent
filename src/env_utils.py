"""Environment loading and strict UTC / exchange-close alignment helpers."""

import os
import re
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import pytz


def load_env_file(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from .env without requiring python-dotenv."""
    target = env_path or Path(__file__).resolve().parent.parent / ".env"
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def parse_to_utc(raw_ts: str, default_tz: str = "UTC") -> datetime:
    """Parse ISO-8601, epoch, or exchange-local timestamp strings into aware UTC datetime."""
    if raw_ts is None or str(raw_ts).strip() == "":
        return datetime.now(timezone.utc)

    text = str(raw_ts).strip()
    if text.isdigit():
        epoch = int(text)
        if epoch > 10**12:
            epoch = epoch // 1000
        return datetime.fromtimestamp(epoch, tz=timezone.utc)

    # Normalize trailing Z
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"

    # Korean relative timestamps from Blind (방금, N분, N시간, 어제, N일, MM.DD)
    tz_obj = pytz.timezone(default_tz)
    now_local = datetime.now(tz_obj)
    clean_rel = text.replace("작성시간", "").strip()
    if clean_rel in ("방금", "방금 전", "just now"):
        return now_local.astimezone(timezone.utc)
    if clean_rel == "어제":
        return (now_local - timedelta(days=1)).astimezone(timezone.utc)
    m_rel = re.match(r"^(\d+)\s*(분|시간|일)\s*(?:전)?$", clean_rel)
    if m_rel:
        val, unit = int(m_rel.group(1)), m_rel.group(2)
        delta = timedelta(minutes=val) if unit == "분" else (timedelta(hours=val) if unit == "시간" else timedelta(days=val))
        return (now_local - delta).astimezone(timezone.utc)
    m_mmdd = re.match(r"^(\d{1,2})\.(\d{1,2})$", clean_rel)
    if m_mmdd:
        mo, dy = int(m_mmdd.group(1)), int(m_mmdd.group(2))
        yr = now_local.year
        candidate = tz_obj.localize(datetime(yr, mo, dy, 12, 0))
        if candidate > now_local + timedelta(days=2):
            candidate = tz_obj.localize(datetime(yr - 1, mo, dy, 12, 0))
        return candidate.astimezone(timezone.utc)

    # Common Naver/Daum/HK forum date formats
    formats = [
        "%Y.%m.%d %H:%M",
        "%Y.%m.%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d",
    ]
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        dt = None
        for fmt in formats:
            try:
                dt = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if dt is None:
            return datetime.now(timezone.utc)

    if dt.tzinfo is None:
        tz = pytz.timezone(default_tz)
        dt = tz.localize(dt)
    return dt.astimezone(timezone.utc)


def align_post_to_trading_date(
    timestamp_utc: datetime,
    exchange_tz_name: str,
    close_hour: int,
    close_minute: int,
    trading_dates: Optional[List[str]] = None,
) -> str:
    """
    Strictly causal alignment of a UTC timestamp to a trading bar date.

    Any post arriving AFTER the exchange market close (e.g., 16:00 HKT or 15:30 KST)
    cannot be known before that day's close, so it is rolled forward to the next
    calendar/trading day to eliminate look-ahead bias.
    """
    tz = pytz.timezone(exchange_tz_name)
    local_dt = timestamp_utc.astimezone(tz)
    cutoff = time(close_hour, close_minute)

    effective_date = local_dt.date()
    if local_dt.time() > cutoff:
        effective_date = effective_date + timedelta(days=1)

    # Roll weekend posts forward to Monday
    while effective_date.weekday() >= 5:
        effective_date = effective_date + timedelta(days=1)

    date_str = effective_date.isoformat()
    if trading_dates:
        # Snap to the first trading date >= effective_date if available
        for td in trading_dates:
            if td >= date_str:
                return td
        return trading_dates[-1]
    return date_str
