"""Translate local conditions into a companion habitat snapshot."""

import os
from contextlib import suppress
from datetime import datetime
from threading import Lock
from typing import Any

from brain import db, device_hub, time_utils, weather_engine

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _SystemPowerStatus(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte),
            ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte),
            ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", wintypes.DWORD),
            ("BatteryFullLifeTime", wintypes.DWORD),
        ]


_cpu_lock = Lock()
_last_cpu_sample: tuple[int, int, int] | None = None

_SENSATIONS = {
    "quiet_waiting": "星光落在档案架上，我在这里安静地等你回来。",
    "wandering": "这会儿很安静，我在记忆书架间慢慢翻着旧故事，等你回来。",
    "gentle_vigil": "夜深了，屏幕边还透着一点微光，我就在这里轻轻陪着你。",
    "warm_focus": "主机送来一点暖风，风扇轻轻嗡着，我在桌角陪你专心忙。",
    "cozy_rain": "窗外的天气湿漉漉的，我把小灯打开，陪你在窗边待一会儿。",
    "close_warmth": "耳机旁留着一小片暖光，我就坐在这儿陪你。",
    "calm_presence": "小窗透进柔和的光，桌上的灯也暖暖的，我在这里陪着你。",
}


def _read_cpu_percent() -> float | None:
    global _last_cpu_sample

    with _cpu_lock:
        idle = wintypes.FILETIME()
        kernel = wintypes.FILETIME()
        user = wintypes.FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None

        sample = tuple((value.dwHighDateTime << 32) | value.dwLowDateTime for value in (idle, kernel, user))
        previous = _last_cpu_sample
        _last_cpu_sample = sample
        if previous is None:
            return None

        idle_delta, kernel_delta, user_delta = (current - last for current, last in zip(sample, previous))
        total_delta = kernel_delta + user_delta  # Windows includes idle time in kernel time.
        if total_delta <= 0:
            return None
        return round(max(0.0, min(100.0, 100.0 * (1.0 - idle_delta / total_delta))), 1)


def read_host_vitals() -> dict[str, Any]:
    """Read Windows host vitals without blocking for a second CPU sample."""
    vitals = dict.fromkeys(("cpu_percent", "memory_percent", "battery_percent", "on_ac_power"))
    if os.name != "nt":
        return vitals

    with suppress(Exception):
        vitals["cpu_percent"] = _read_cpu_percent()

    with suppress(Exception):
        memory = _MemoryStatusEx()
        memory.dwLength = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            vitals["memory_percent"] = float(memory.dwMemoryLoad)

    with suppress(Exception):
        power = _SystemPowerStatus()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)):
            if power.BatteryLifePercent != 255:
                vitals["battery_percent"] = power.BatteryLifePercent
            if power.ACLineStatus in (0, 1):
                vitals["on_ac_power"] = power.ACLineStatus == 1

    return vitals


def _pick_cyber_room(
    user_status: str, hour: int, active_scene: str, cpu_percent: float | None, weather_summary: str
) -> tuple[str, str, str]:
    if user_status == "AWAY":
        if 0 <= hour < 5 or hour >= 23:
            return "starlight_archive", "星空记忆档案室", "quiet_waiting"
        return "digital_library", "记忆书架与信息海", "wandering"
    if 0 <= hour < 5:
        return "late_night_corner", "深夜微光角落", "gentle_vigil"
    if active_scene in ("coding", "general") and (cpu_percent or 0) >= 45:
        return "desk_corner", "电脑桌角陪你忙", "warm_focus"
    if any(marker in weather_summary for marker in ("雨", "雪", "雷")):
        return "rain_window", "听雨小窗台", "cozy_rain"
    if active_scene in ("gaming", "video", "browsing") or hour >= 19:
        return "headset_side", "守在耳机旁", "close_warmth"
    return "sunny_desk", "暖灯小窗", "calm_presence"


def sense_cyber_habitat(
    *, now: datetime | None = None, active_window: dict[str, str] | None = None
) -> dict[str, Any]:
    """Describe the current habitat using local state and cached weather."""
    now = now or time_utils.now_local()
    try:
        user_status = db.get_user_state().get("status") or "UNKNOWN"
    except Exception:
        user_status = "UNKNOWN"
    try:
        online_devices = [device for device in device_hub.list_devices() if device.get("online")]
    except Exception:
        online_devices = []
    try:
        weather = weather_engine.get_cached_weather() or {}
        weather_summary = weather.get("condition") or weather.get("summary") or ""
    except Exception:
        weather_summary = ""

    host_vitals = read_host_vitals()
    window = active_window or {}
    active_scene = window.get("scene") or window.get("active_scene") or "general"
    room_id, room_name, atmosphere = _pick_cyber_room(
        user_status, now.hour, active_scene, host_vitals["cpu_percent"], weather_summary
    )
    return {
        "room_id": room_id,
        "room_name": room_name,
        "atmosphere": atmosphere,
        "day_period": time_utils.get_day_period_zh(now),
        "time_label": now.strftime("%H:%M"),
        "user_status": user_status,
        "online_devices": online_devices,
        "weather_summary": weather_summary,
        "host_vitals": host_vitals,
        "sensation_line": _SENSATIONS[atmosphere],
        "sensed_at": now.strftime("%Y-%m-%d %H:%M:%S"),
    }


def format_habitat_context(snapshot: dict[str, Any]) -> str:
    """Format the companion's habitat as a compact context line."""
    return f"【赛博栖息地感知】我在「{snapshot['room_name']}」：{snapshot['sensation_line']}"
