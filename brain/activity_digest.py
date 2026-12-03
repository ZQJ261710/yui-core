"""Summarize recent foreground-window changes for conversation context."""

import re
from itertools import groupby
from pathlib import PureWindowsPath
from typing import Any

from brain.time_utils import format_duration_zh, parse_utc_to_local

_APPS = {
    "code": ("VS Code", "coding"),
    "code - insiders": ("VS Code", "coding"),
    "cursor": ("Cursor", "coding"),
    "antigravity": ("Antigravity", "coding"),
    "windsurf": ("Windsurf", "coding"),
    "devenv": ("Visual Studio", "coding"),
    "chrome": ("Chrome", "browsing"),
    "msedge": ("Edge", "browsing"),
    "firefox": ("Firefox", "browsing"),
    "brave": ("Brave", "browsing"),
    "opera": ("Opera", "browsing"),
    "vivaldi": ("Vivaldi", "browsing"),
    "discord": ("Discord", "chat"),
    "wechat": ("微信", "chat"),
    "weixin": ("微信", "chat"),
    "qq": ("QQ", "chat"),
    "telegram": ("Telegram", "chat"),
    "slack": ("Slack", "chat"),
    "spotify": ("Spotify", "other"),
    "bilibili": ("B站", "video"),
    "vlc": ("VLC", "video"),
    "mpv": ("mpv", "video"),
    "steam": ("Steam", "game"),
    "minecraft": ("Minecraft", "game"),
    "cs2": ("Counter-Strike 2", "game"),
    "winword": ("Word", "office"),
    "excel": ("Excel", "office"),
    "powerpnt": ("PowerPoint", "office"),
    "outlook": ("Outlook", "office"),
    "explorer": ("文件资源管理器", "other"),
}
_TITLE_ALIASES = {
    "VS Code": {"visual studio code", "visual studio code - insiders"},
    "Chrome": {"google chrome"},
    "Edge": {"microsoft edge"},
    "Firefox": {"mozilla firefox"},
    "VLC": {"vlc media player", "vlc 媒体播放器"},
    "B站": {"哔哩哔哩", "bilibili"},
    "Word": {"microsoft word"},
    "Excel": {"microsoft excel"},
    "PowerPoint": {"microsoft powerpoint"},
}
_TITLE_SEPARATOR = r"\s+[-–—|·]\s+|\s*｜\s*"
_SITE_SEPARATOR = rf"(?:{_TITLE_SEPARATOR}|\s*[_|]\s*)"
_SITES = tuple(
    (app, category, re.compile(
        rf"{_SITE_SEPARATOR}(?:{brand})$|^(?:{brand})(?:{_SITE_SEPARATOR}|$)", re.IGNORECASE,
    ))
    for app, category, brand in (
        ("B站", "video", r"哔哩哔哩(?:[_\s]+bilibili)?|bilibili|B站"),
        ("YouTube", "video", "YouTube"),
        ("GitHub", "coding", "GitHub"),
        ("知乎", "browsing", "知乎"),
    )
)
_ACTIONS = {
    "coding": "处理",
    "video": "看",
    "chat": "查看",
    "game": "玩",
    "browsing": "浏览",
    "office": "处理",
    "other": "查看",
}


def clean_window_activity(process_name: str, window_title: str) -> dict[str, str]:
    """Turn a process name and window title into a readable app and topic."""
    executable = PureWindowsPath(process_name.strip()).name
    app_name = executable[:-4] if executable.lower().endswith(".exe") else executable
    process = app_name.casefold()
    app, category = _APPS.get(process, (app_name or "桌面", "other"))
    if process.startswith("pycharm"):
        app, category = "PyCharm", "coding"

    topic = " ".join(window_title.split())
    aliases = {*_TITLE_ALIASES.get(app, ()), app.casefold()}
    for alias in sorted(aliases, key=len, reverse=True):
        clean_topic = re.sub(
            rf"(?:^|(?:{_TITLE_SEPARATOR})){re.escape(alias)}$", "", topic, flags=re.IGNORECASE,
        )
        if clean_topic != topic:
            topic = clean_topic.strip()
            break

    if category == "browsing" or not process:
        for site, site_category, pattern in _SITES:
            match = pattern.search(topic)
            if match:
                page = (topic[:match.start()] + topic[match.end():]).strip()
                return {"app": site, "topic": page, "category": site_category}

    if app in {"VS Code", "Cursor", "Antigravity", "Windsurf", "Visual Studio", "PyCharm"}:
        parts = re.split(_TITLE_SEPARATOR, topic)
        # JetBrains puts the project before the active file.
        topic = parts[0] if app == "PyCharm" else parts[-1]
        topic = topic.removesuffix(" (Workspace)")

    return {"app": app, "topic": topic, "category": category}


def format_activity_digest(logs: list[dict[str, Any]], max_items: int = 4) -> str:
    """Describe the latest distinct activities and their observed durations."""
    if max_items <= 0:
        return ""

    entries = []
    for log in logs:
        process = str(log.get("process_name") or "").strip()
        title = str(log.get("window_title") or "").strip()
        if process or title:
            timestamp = parse_utc_to_local(log.get("timestamp")) or parse_utc_to_local(log.get("created_at"))
            entries.append((timestamp, clean_window_activity(process, title)))

    # The database returns oldest first. Use the timestamps to detect callers
    # that provide newest first, while keeping undated rows in their sequence.
    dated = [timestamp for timestamp, _ in entries if timestamp is not None]
    if dated and dated[0] > dated[-1]:
        entries.reverse()

    groups = [
        list(group)
        for _, group in groupby(entries, key=lambda entry: (entry[1]["app"], entry[1]["topic"]))
    ]
    summaries = []
    first_group = max(0, len(groups) - max_items)
    for index in reversed(range(first_group, len(groups))):
        current = index == len(groups) - 1
        group = groups[index]
        start, activity = group[0]
        end = group[-1][0]
        # A completed activity lasts until the next foreground-window change.
        if not current:
            end = groups[index + 1][0][0] or end

        app, topic, category = activity["app"], activity["topic"], activity["category"]
        prefix = "当前正在" if current else "此前在"
        summary = f"{prefix} {app}" if topic else f"{'当前正在使用' if current else '此前使用了'} {app}"
        if topic:
            if len(topic) > 64:
                topic = f"{topic[:63]}…"
            action = "听" if app == "Spotify" else _ACTIONS[category]
            subject = f" {topic}" if category == "coding" else f"「{topic}」"
            summary += f" {action}{subject}"
        if start is not None and end is not None:
            seconds = (end - start).total_seconds()
            if seconds >= 60:
                summary += f"（约 {format_duration_zh(seconds)}）"
        summaries.append(summary)

    return "；".join(summaries)
