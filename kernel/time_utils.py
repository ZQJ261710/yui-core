"""Platform-independent timezone and timestamp helpers for the v2 kernel."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TIMEZONE = "Europe/Madrid"
WEEKDAYS_ZH = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

_LOGGER = logging.getLogger(__name__)
_WARNED_FALLBACKS: set[str] = set()

_FALLBACK_OFFSETS_HOURS: dict[str, int] = {
    "utc": 0,
    "etc/utc": 0,
    "gmt": 0,
    "europe/london": 0,
    "europe/madrid": 1,
    "europe/paris": 1,
    "europe/berlin": 1,
    "europe/rome": 1,
    "asia/shanghai": 8,
    "asia/hong_kong": 8,
    "asia/taipei": 8,
    "asia/singapore": 8,
    "asia/tokyo": 9,
    "america/new_york": -5,
    "america/los_angeles": -8,
}


def resolve_timezone(tz_name: Optional[str] = DEFAULT_TIMEZONE) -> tzinfo:
    """Resolve an IANA timezone name with a deterministic fallback when tzdata is absent."""
    name = (tz_name or "").strip() or DEFAULT_TIMEZONE
    if name.upper() == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        key = name.casefold()
        offset_hours = _FALLBACK_OFFSETS_HOURS.get(key)
        if name not in _WARNED_FALLBACKS:
            _WARNED_FALLBACKS.add(name)
            _LOGGER.warning(
                "IANA timezone %r unavailable locally (missing tzdata); falling back to fixed offset UTC%+d",
                name,
                offset_hours if offset_hours is not None else 0,
            )
        if offset_hours is None:
            return timezone.utc
        if offset_hours == 0:
            return timezone.utc
        return timezone(timedelta(hours=offset_hours), name=name)


def now_utc() -> datetime:
    """Return current UTC timezone-aware datetime."""
    return datetime.now(timezone.utc)


def to_iso_utc(dt: Optional[datetime] = None) -> str:
    """Format a datetime as ISO-8601 UTC ('YYYY-MM-DDTHH:MM:SSZ')."""
    target = dt or now_utc()
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    return target.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp into UTC timezone-aware datetime."""
    raw = (ts or "").strip()
    if not raw:
        raise ValueError("Timestamp string cannot be empty")
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def now_in_tz(tz_name: Optional[str] = DEFAULT_TIMEZONE) -> datetime:
    """Return current timezone-aware datetime in the specified timezone."""
    return datetime.now(resolve_timezone(tz_name))


def parse_timestamp(
    ts: Optional[str], tz_name: Optional[str] = DEFAULT_TIMEZONE
) -> Optional[datetime]:
    """Parse ISO-8601 or legacy 'YYYY-MM-DD HH:MM:SS' timestamps into the target timezone."""
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    target_tz = resolve_timezone(tz_name)
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=target_tz)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=target_tz)
        return dt.astimezone(target_tz)
    except ValueError:
        return None


def local_date_str(
    tz_name: Optional[str] = DEFAULT_TIMEZONE, now: Optional[datetime] = None
) -> str:
    """Return YYYY-MM-DD date string in the specified timezone."""
    target_tz = resolve_timezone(tz_name)
    dt = now.astimezone(target_tz) if now is not None else now_in_tz(tz_name)
    return dt.date().isoformat()


def format_local_datetime(dt: datetime) -> str:
    """Format datetime as 'YYYY-MM-DD HH:MM'."""
    return dt.strftime("%Y-%m-%d %H:%M")


def format_short_timestamp(dt: datetime) -> str:
    """Format datetime as 'MM-DD HH:MM'."""
    return dt.strftime("%m-%d %H:%M")


def get_weekday_zh(dt: datetime) -> str:
    """Return Chinese weekday name for the given datetime."""
    return WEEKDAYS_ZH[dt.weekday()]


def get_day_period_zh(dt: datetime) -> str:
    """Return Chinese period-of-day label for the given datetime."""
    hour = dt.hour
    if hour < 5:
        return "凌晨"
    if hour < 8:
        return "清晨"
    if hour < 11:
        return "上午"
    if hour < 14:
        return "中午"
    if hour < 18:
        return "下午"
    if hour < 20:
        return "傍晚"
    if hour < 23:
        return "晚上"
    return "深夜"


def format_duration_zh(seconds: float) -> str:
    """Format elapsed seconds into concise Chinese duration text."""
    sec = max(0.0, float(seconds))
    if sec < 60:
        return "不到 1 分钟"
    if sec < 3600:
        return f"{int(sec // 60)} 分钟"
    if sec < 86400:
        hours = int(sec // 3600)
        mins = int((sec % 3600) // 60)
        return f"{hours} 小时 {mins} 分钟" if mins > 0 else f"{hours} 小时"
    days = int(sec // 86400)
    hours = int((sec % 86400) // 3600)
    return f"{days} 天 {hours} 小时" if hours > 0 else f"{days} 天"
