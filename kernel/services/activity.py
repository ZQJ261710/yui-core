"""Cross-platform activity classification, digest formatting, and temporal awareness."""

from __future__ import annotations

import re
from datetime import datetime
from itertools import groupby
from typing import Any, Optional

from kernel import time_utils

DEFAULT_DESKTOP_EVENT_TTL_SEC = 1800.0
DEFAULT_EVENT_TTL_SEC = 10800.0
DEFAULT_STM_TTL_SEC = 21600.0
_BACKGROUND_ASSISTANT_CHANNELS = frozenset({"proactive", "reminder", "system"})
_BACKGROUND_LEGACY_SOURCES = frozenset({"proactive", "reminder", "screen_watch"})

_SCENE_PROCESSES = {
    "coding": {
        "code",
        "code - insiders",
        "devenv",
        "cursor",
        "windsurf",
        "antigravity",
        "pycharm",
        "pycharm64",
        "idea",
        "idea64",
        "webstorm64",
        "windowsterminal",
        "wt",
        "pwsh",
        "cmd",
        "bash",
        "zsh",
        "fish",
        "sh",
        "iterm2",
        "alacritty",
        "kitty",
    },
    "gaming": {
        "minecraft",
        "valorant-win64-shipping",
        "genshinimpact",
        "yuanshen",
        "cs2",
        "eldenring",
        "league of legends",
        "starrail",
        "steam",
    },
    "video": {"vlc", "potplayer", "potplayermini64", "mpv", "wmplayer", "bilibili"},
    "music": {"cloudmusic", "qqmusic", "spotify", "kugou", "kuwo", "foobar2000", "applemusic"},
    "chat": {"discord", "wechat", "weixin", "telegram", "whatsapp", "teams", "slack", "qq"},
    "browsing": {"chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "safari"},
}

_SCENE_TITLES = {
    "coding": ("visual studio", "github", "gitlab", "pycharm", "jupyter", "terminal"),
    "gaming": ("minecraft", "valorant", "genshin impact", "原神", "英雄联盟", "honkai: star rail"),
    "video": ("youtube", "bilibili", "哔哩哔哩", "netflix", "twitch", "prime video"),
    "chat": ("discord", "telegram", "whatsapp", "微信", "slack"),
    "studying": ("lingyuan-study", "pomodoro", "番茄钟", "anki", "notion", "obsidian"),
}

_APPS = {
    "code": ("VS Code", "coding"),
    "cursor": ("Cursor", "coding"),
    "antigravity": ("Antigravity", "coding"),
    "windsurf": ("Windsurf", "coding"),
    "devenv": ("Visual Studio", "coding"),
    "chrome": ("Chrome", "browsing"),
    "msedge": ("Edge", "browsing"),
    "firefox": ("Firefox", "browsing"),
    "discord": ("Discord", "chat"),
    "wechat": ("微信", "chat"),
    "weixin": ("微信", "chat"),
    "qq": ("QQ", "chat"),
    "telegram": ("Telegram", "chat"),
    "cloudmusic": ("网易云音乐", "music"),
    "qqmusic": ("QQ音乐", "music"),
    "kugou": ("酷狗音乐", "music"),
    "kuwo": ("酷我音乐", "music"),
    "spotify": ("Spotify", "music"),
    "bilibili": ("B站", "video"),
    "vlc": ("VLC", "video"),
    "mpv": ("mpv", "video"),
    "steam": ("Steam", "game"),
    "minecraft": ("Minecraft", "game"),
    "cs2": ("Counter-Strike 2", "game"),
}

_TITLE_SEPARATOR = r"\s+[-–—|·]\s+|\s*｜\s*"
_ACTIONS = {
    "coding": "处理",
    "video": "看",
    "music": "听",
    "chat": "查看",
    "game": "玩",
    "browsing": "浏览",
    "office": "处理",
    "other": "查看",
}


def _basename(path_or_name: str) -> str:
    parts = [p for p in re.split(r"[/\\]", (path_or_name or "").strip()) if p]
    return parts[-1] if parts else ""


def _process_stem(process_name: str) -> str:
    name = _basename(process_name).casefold()
    return name[:-4] if name.endswith(".exe") else name


def classify_scene(
    event_type: str = "window_heartbeat",
    process_name: str = "",
    window_title: str = "",
    payload: Optional[dict[str, Any]] = None,
) -> str:
    """Classify both non-desktop events (study/IoT/voice) and desktop window heartbeats."""
    ev = (event_type or "").strip().lower()
    if ev in {"focus_completed", "pomodoro_completed", "focus_started"}:
        return "study_focus"
    if ev in {"task_updated", "study_milestone", "study_progress"}:
        return "studying"
    if ev in {"environment", "sensor_reading"}:
        return "environment"
    if ev == "presence":
        return "presence"
    if ev in {"voice_joined", "voice_greet"}:
        return "voice"

    proc = _process_stem(process_name)
    for scene, procs in _SCENE_PROCESSES.items():
        if scene != "browsing" and proc in procs:
            return scene

    title_low = (window_title or "").casefold()
    for scene, keywords in _SCENE_TITLES.items():
        if any(kw in title_low for kw in keywords):
            return scene

    if payload and any(k in payload for k in ("subject", "pomodoro_minutes", "task_title")):
        return "studying"

    return "browsing" if proc in _SCENE_PROCESSES["browsing"] else "general"


def clean_window_activity(process_name: str, window_title: str) -> dict[str, str]:
    app_name = _basename(process_name)
    if app_name.lower().endswith(".exe"):
        app_name = app_name[:-4]
    process = app_name.casefold()
    app, category = _APPS.get(process, (app_name or "桌面", "other"))
    if process.startswith("pycharm"):
        app, category = "PyCharm", "coding"
    topic = " ".join((window_title or "").split())
    if app in {"VS Code", "Cursor", "Antigravity", "Windsurf", "Visual Studio", "PyCharm"}:
        parts = re.split(_TITLE_SEPARATOR, topic)
        topic = parts[0] if app == "PyCharm" else parts[-1]
        topic = topic.removesuffix(" (Workspace)")
    return {"app": app, "topic": topic, "category": category}


def _describe_non_desktop_event(ev: dict[str, Any]) -> str:
    etype = str(ev.get("event_type") or "").strip().lower()
    payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
    if etype in {"focus_completed", "pomodoro_completed"}:
        subject = str(payload.get("subject") or payload.get("task_title") or "专注学习").strip()
        mins = payload.get("duration_minutes") or payload.get("minutes")
        dur_hint = f"（{mins} 分钟）" if mins else ""
        return f"完成了「{subject}」番茄专注{dur_hint}"
    if etype in {"task_updated", "study_milestone", "study_progress"}:
        task = str(payload.get("title") or payload.get("task_title") or payload.get("subject") or "学习任务").strip()
        status = str(payload.get("status") or "").strip()
        return f"更新了任务「{task}」" + (f"（{status}）" if status else "")
    if etype in {"environment", "sensor_reading"}:
        parts = []
        if payload.get("temperature_c") is not None:
            parts.append(f"室温 {payload['temperature_c']}°C")
        if payload.get("humidity") is not None:
            parts.append(f"湿度 {payload['humidity']}%")
        if payload.get("light_lux") is not None:
            parts.append(f"光照 {payload['light_lux']}lx")
        return "硬件环境读数：" + ("，".join(parts) if parts else "已更新")
    if etype == "presence":
        state = str(payload.get("state") or ("有人" if payload.get("present") else "离开")).strip()
        room = str(payload.get("room") or payload.get("location_hint") or "").strip()
        return f"位置/存在感知：{room} {state}".strip()
    if etype == "user_left":
        return "暂时离开了设备前"
    if etype == "user_returned":
        return "回到了设备前"
    return etype or "活动"


def filter_fresh_events(
    events: list[dict[str, Any]],
    *,
    now: Optional[datetime] = None,
    timezone: str = time_utils.DEFAULT_TIMEZONE,
    desktop_max_age_sec: float = DEFAULT_DESKTOP_EVENT_TTL_SEC,
    other_max_age_sec: float = DEFAULT_EVENT_TTL_SEC,
) -> list[dict[str, Any]]:
    """Drop stale desktop window heartbeats (>30m) and expired activity events."""
    if not events:
        return []
    zone = time_utils.resolve_timezone(timezone)
    ref_now = (
        (now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone))
        if now is not None
        else time_utils.now_in_tz(timezone)
    )
    fresh: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ts = time_utils.parse_timestamp(ev.get("timestamp"), timezone)
        if ts is None:
            continue
        etype = str(ev.get("event_type") or "window_heartbeat").strip().lower()
        max_age = desktop_max_age_sec if etype == "window_heartbeat" else other_max_age_sec
        age_sec = (ref_now - ts).total_seconds()
        if -60.0 <= age_sec <= max_age:
            fresh.append(ev)
    return fresh


def format_activity_digest(
    events: list[dict[str, Any]],
    *,
    timezone: str = time_utils.DEFAULT_TIMEZONE,
    max_items: int = 4,
    now: Optional[datetime] = None,
    desktop_max_age_sec: float = DEFAULT_DESKTOP_EVENT_TTL_SEC,
    other_max_age_sec: float = DEFAULT_EVENT_TTL_SEC,
) -> str:
    """Summarize fresh desktop and non-desktop activity events for trailing context."""
    if max_items <= 0 or not events:
        return ""

    zone = time_utils.resolve_timezone(timezone)
    ref_now = (
        (now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone))
        if now is not None
        else time_utils.now_in_tz(timezone)
    )
    events = filter_fresh_events(
        events,
        now=ref_now,
        timezone=timezone,
        desktop_max_age_sec=desktop_max_age_sec,
        other_max_age_sec=other_max_age_sec,
    )
    if not events:
        return ""

    non_desktop: list[str] = []
    window_entries: list[tuple[Optional[datetime], dict[str, str]]] = []
    for ev in events:
        etype = str(ev.get("event_type") or "window_heartbeat").strip().lower()
        proc = str(ev.get("process_name") or "").strip()
        title = str(ev.get("window_title") or "").strip()
        if etype != "window_heartbeat" or not (proc or title):
            desc = _describe_non_desktop_event(ev)
            if desc and (not non_desktop or non_desktop[-1] != desc):
                non_desktop.append(desc)
            continue
        ts = time_utils.parse_timestamp(ev.get("timestamp"), timezone)
        window_entries.append((ts, clean_window_activity(proc, title)))

    summaries: list[str] = []
    if non_desktop:
        summaries.extend(reversed(non_desktop[-max_items:]))

    if window_entries and len(summaries) < max_items:
        groups = [
            list(grp)
            for _, grp in groupby(window_entries, key=lambda e: (e[1]["app"], e[1]["topic"]))
        ]
        remaining = max_items - len(summaries)
        start_idx = max(0, len(groups) - remaining)
        for index in reversed(range(start_idx, len(groups))):
            current = index == len(groups) - 1
            grp = groups[index]
            start_dt, act = grp[0]
            end_dt = grp[-1][0]
            if not current:
                end_dt = groups[index + 1][0][0] or end_dt
            app, topic, cat = act["app"], act["topic"], act["category"]
            is_live = current and end_dt is not None and (ref_now - end_dt).total_seconds() <= 300.0
            prefix = "当前正在" if is_live else ("近期在" if current else "此前在")
            line = (
                f"{prefix} {app}"
                if topic
                else f"{'当前正在使用' if is_live else ('近期使用了' if current else '此前使用了')} {app}"
            )
            if topic:
                short_topic = f"{topic[:63]}…" if len(topic) > 64 else topic
                verb = "听" if app == "Spotify" else _ACTIONS.get(cat, "查看")
                subj = f" {short_topic}" if cat == "coding" else f"「{short_topic}」"
                line += f" {verb}{subj}"
            if start_dt is not None and end_dt is not None:
                secs = (end_dt - start_dt).total_seconds()
                if secs >= 60:
                    line += f"（约 {time_utils.format_duration_zh(secs)}）"
            summaries.append(line)

    return "；".join(summaries[:max_items])


def build_time_awareness_block(
    now_local: datetime,
    presence: Optional[dict[str, Any]],
    last_chat_msg: Optional[dict[str, Any]],
    latest_stm: Optional[dict[str, Any]],
    *,
    timezone: str = time_utils.DEFAULT_TIMEZONE,
    stm_max_age_sec: float = DEFAULT_STM_TTL_SEC,
) -> str:
    head = (
        f"现在 {time_utils.format_local_datetime(now_local)} "
        f"{time_utils.get_weekday_zh(now_local)}{time_utils.get_day_period_zh(now_local)}"
    )
    if last_chat_msg and last_chat_msg.get("created_at"):
        last_dt = time_utils.parse_timestamp(last_chat_msg.get("created_at"), timezone)
        if last_dt is not None:
            elapsed = max(0.0, (now_local - last_dt).total_seconds())
            if elapsed >= 900:
                head += f"，距上次聊已过 {time_utils.format_duration_zh(elapsed)}"

    parts = [head]
    pres = presence or {}
    status = pres.get("status")
    if status == "AT_PC":
        parts.append("对方在线/在设备前")
    elif status == "AWAY" and pres.get("last_left_at"):
        left_dt = time_utils.parse_timestamp(pres.get("last_left_at"), timezone)
        if left_dt is not None:
            elapsed = max(0.0, (now_local - left_dt).total_seconds())
            parts.append(f"对方已离开约 {time_utils.format_duration_zh(elapsed)}")

    if latest_stm and latest_stm.get("content"):
        stm_dt = time_utils.parse_timestamp(latest_stm.get("created_at"), timezone)
        if stm_dt is not None:
            elapsed = max(0.0, (now_local - stm_dt).total_seconds())
            if elapsed <= stm_max_age_sec:
                age_hint = f"{time_utils.format_duration_zh(elapsed)}前" if elapsed >= 1800 else ""
                prefix = f"刚忙完（{age_hint}）：" if age_hint else "刚忙完："
                parts.append(f"{prefix}{latest_stm['content']}")

    return "；".join(parts)


def find_last_conversation_message(
    history: list[dict[str, Any]],
    *,
    persona_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Return the latest interactive conversation row for persona_id, ignoring unilateral chimes."""
    target_persona = (persona_id or "").strip()
    for item in reversed(history or ()):
        if not isinstance(item, dict):
            continue
        row_persona = str(item.get("persona_id") or "").strip()
        if target_persona and row_persona and row_persona != target_persona:
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        if role == "assistant":
            channel = str(item.get("channel") or item.get("source") or "").strip().lower()
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            legacy_source = str(meta.get("legacy_source") or "").strip().lower()
            if (
                channel in _BACKGROUND_ASSISTANT_CHANNELS
                or legacy_source in _BACKGROUND_LEGACY_SOURCES
            ):
                continue
        return item
    return None


def format_time_gap_block(
    now_local: datetime,
    last_chat_msg: Optional[dict[str, Any]],
    *,
    timezone: str = time_utils.DEFAULT_TIMEZONE,
    min_gap_sec: float = 1800.0,
) -> str:
    """Format a standalone tail notice when significant time has passed since the last conversation."""
    if not last_chat_msg or not last_chat_msg.get("created_at"):
        return ""
    last_dt = time_utils.parse_timestamp(last_chat_msg.get("created_at"), timezone)
    if last_dt is None:
        return ""
    zone = time_utils.resolve_timezone(timezone)
    ref_now = (
        now_local.replace(tzinfo=zone)
        if now_local.tzinfo is None
        else now_local.astimezone(zone)
    )
    elapsed = (ref_now - last_dt).total_seconds()
    if elapsed < max(0.0, float(min_gap_sec)):
        return ""
    return f"[时间间隔] 距离上次对话已过去约 {time_utils.format_duration_zh(elapsed)}。"
