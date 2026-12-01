from datetime import datetime, timezone
from typing import Any, Optional

WEEKDAYS_ZH = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def now_local() -> datetime:
    """Return current timezone-aware local datetime."""
    return datetime.now().astimezone()


def parse_utc_to_local(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 UTC timestamp string and convert it to local timezone."""
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone()
    except ValueError:
        return None


def parse_local_str(ts: Optional[str]) -> Optional[datetime]:
    """Parse a local timestamp string ('%Y-%m-%d %H:%M:%S' or ISO) into local tz-aware datetime."""
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    local_tz = datetime.now().astimezone().tzinfo
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=local_tz)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=local_tz)
        return dt.astimezone()
    except ValueError:
        return None


def format_local_datetime(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def format_short_timestamp(dt: datetime) -> str:
    return dt.strftime("%m-%d %H:%M")


def get_weekday_zh(dt: datetime) -> str:
    return WEEKDAYS_ZH[dt.weekday()]


def get_day_period_zh(dt: datetime) -> str:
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


def build_time_awareness_block(
    now: datetime,
    user_state: Optional[dict[str, Any]],
    last_chat_msg: Optional[dict[str, Any]],
    latest_mem: Optional[dict[str, Any]],
) -> str:
    """Format real-world temporal awareness and user state for the live prompt tail."""
    lines = [
        f"当前本地时间：{format_local_datetime(now)}（{get_weekday_zh(now)} · {get_day_period_zh(now)}）"
    ]

    if last_chat_msg and last_chat_msg.get("created_at"):
        last_dt = parse_local_str(last_chat_msg.get("created_at"))
        if last_dt is not None:
            elapsed = max(0.0, (now - last_dt).total_seconds())
            if elapsed < 120:
                lines.append("对话间隔：距离上一条消息不到 2 分钟（正在连续对话中）")
            else:
                lines.append(
                    f"对话间隔：距离上次互动已过去 {format_duration_zh(elapsed)}（上次于 {format_short_timestamp(last_dt)}）"
                )
        else:
            lines.append("对话间隔：暂无历史对话记录")
    else:
        lines.append("对话间隔：暂无历史对话记录")

    state = user_state or {}
    if state.get("last_greeted_at"):
        greet_dt = parse_utc_to_local(state.get("last_greeted_at"))
        if greet_dt is not None:
            elapsed = max(0.0, (now - greet_dt).total_seconds())
            lines.append(f"上次语音打招呼：{format_duration_zh(elapsed)}前")

    status = state.get("status")
    if status == "AT_PC" and state.get("last_active_at"):
        active_dt = parse_utc_to_local(state.get("last_active_at"))
        if active_dt is not None:
            elapsed = max(0.0, (now - active_dt).total_seconds())
            lines.append(f"用户电脑状态：当前在电脑前（最近窗口活动在 {format_duration_zh(elapsed)}前）")
    elif status == "AWAY" and state.get("last_left_at"):
        left_dt = parse_utc_to_local(state.get("last_left_at"))
        if left_dt is not None:
            elapsed = max(0.0, (now - left_dt).total_seconds())
            lines.append(f"用户电脑状态：已离开电脑约 {format_duration_zh(elapsed)}")

    if latest_mem and latest_mem.get("content"):
        mem_dt = parse_utc_to_local(latest_mem.get("created_at"))
        if mem_dt is not None:
            elapsed = max(0.0, (now - mem_dt).total_seconds())
            lines.append(f"近期电脑活动摘要（约 {format_duration_zh(elapsed)}前整理）：{latest_mem['content']}")
        else:
            lines.append(f"近期电脑活动摘要：{latest_mem['content']}")

    return "\n".join(lines)
