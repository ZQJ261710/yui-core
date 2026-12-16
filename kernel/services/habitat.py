"""Headless cyber habitat sensing driven purely by reported events and online devices."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.storage.repositories import KernelRepository

_SENSATIONS = {
    "quiet_waiting": "星光落在档案架上，我在这里安静地等你回来。",
    "wandering": "这会儿很安静，我在记忆书架间慢慢翻着旧故事，等你回来。",
    "gentle_vigil": "夜深了，屏幕边还透着一点微光，我就在这里轻轻陪着你。",
    "study_companion": "台灯亮着温暖的光，我在书桌旁安静陪你一起专注。",
    "warm_focus": "小窗边微风轻轻吹过，我在桌角安静陪你专心忙。",
    "cozy_rain": "窗外的天气湿漉漉的，我把小灯打开，陪你在窗边待一会儿。",
    "close_warmth": "耳机旁留着一小片暖光，我就坐在这儿陪你。",
    "calm_presence": "小窗透进柔和的光，桌上的灯也暖暖的，我在这里陪着你。",
}


def _pick_cyber_room(
    user_status: str,
    hour: int,
    active_scene: str,
    weather_summary: str = "",
) -> tuple[str, str, str]:
    if user_status == "AWAY":
        if 0 <= hour < 5 or hour >= 23:
            return "starlight_archive", "星空记忆档案室", "quiet_waiting"
        return "digital_library", "记忆书架与信息海", "wandering"
    if 0 <= hour < 5:
        return "late_night_corner", "深夜微光角落", "gentle_vigil"
    if active_scene in {"study_focus", "studying"}:
        return "study_desk", "暖灯自习书桌", "study_companion"
    if active_scene == "coding":
        return "desk_corner", "电脑桌角陪你忙", "warm_focus"
    if any(marker in weather_summary for marker in ("雨", "雪", "雷")):
        return "rain_window", "听雨小窗台", "cozy_rain"
    if active_scene in {"gaming", "video", "music", "browsing", "voice"} or hour >= 19:
        return "headset_side", "守在耳机旁", "close_warmth"
    return "sunny_desk", "暖灯小窗", "calm_presence"


class HabitatService:
    """Compute a user's companion habitat snapshot with zero host OS / ctypes calls."""

    def __init__(
        self, repo: KernelRepository, bus: EventBus, config: KernelConfig
    ) -> None:
        self._repo = repo
        self._bus = bus
        self._config = config

    def sense(
        self,
        user_id: str,
        *,
        active_scene: str = "",
        latest_event: Optional[dict[str, Any]] = None,
        weather_summary: str = "",
        now: Optional[datetime] = None,
        desktop_max_age_sec: float = 1800.0,
        other_max_age_sec: float = 10800.0,
    ) -> dict[str, Any]:
        profile = self._repo.get_or_create_profile(
            user_id,
            default_persona_id=self._config.default_persona_id,
            default_timezone=self._config.timezone,
        )
        tz_name = profile.get("timezone") or self._config.timezone
        zone = time_utils.resolve_timezone(tz_name)
        now_loc = (
            (now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone))
            if now is not None
            else time_utils.now_in_tz(tz_name)
        )

        presence = self._repo.get_presence(user_id)
        user_status = str(presence.get("status") or "UNKNOWN")

        ws_devices = self._bus.devices.list_online_devices(user_id)
        persisted_devices = [
            d for d in self._repo.list_devices(user_id) if d.get("online")
        ]

        fresh_event = latest_event if isinstance(latest_event, dict) else None
        scene = active_scene or "general"
        if fresh_event is not None and fresh_event.get("timestamp"):
            ev_dt = time_utils.parse_timestamp(fresh_event.get("timestamp"), tz_name)
            ev_type = str(fresh_event.get("event_type") or "window_heartbeat").strip().lower()
            max_age = desktop_max_age_sec if ev_type == "window_heartbeat" else other_max_age_sec
            if ev_dt is None or (now_loc - ev_dt).total_seconds() > max_age:
                fresh_event = None
                scene = "general"

        payload = (
            fresh_event.get("payload")
            if isinstance(fresh_event, dict)
            and isinstance(fresh_event.get("payload"), dict)
            else {}
        )
        sensor_vitals = {
            k: payload[k]
            for k in ("temperature_c", "humidity", "light_lux", "present")
            if k in payload
        }
        room_id, room_name, atmosphere = _pick_cyber_room(
            user_status, now_loc.hour, scene, weather_summary
        )
        return {
            "user_id": user_id,
            "room_id": room_id,
            "room_name": room_name,
            "atmosphere": atmosphere,
            "active_scene": scene,
            "day_period": time_utils.get_day_period_zh(now_loc),
            "time_label": now_loc.strftime("%H:%M"),
            "user_status": user_status,
            "online_ws_devices": len(ws_devices),
            "online_reported_devices": len(persisted_devices),
            "sensor_vitals": sensor_vitals,
            "weather_summary": weather_summary,
            "sensation_line": _SENSATIONS[atmosphere],
            "sensed_at": time_utils.format_local_datetime(now_loc),
        }

    @staticmethod
    def format_habitat_context(snapshot: dict[str, Any]) -> str:
        line = f"【赛博栖息地感知】我在「{snapshot['room_name']}」：{snapshot['sensation_line']}"
        vitals = snapshot.get("sensor_vitals") or {}
        if vitals:
            bits = []
            if vitals.get("temperature_c") is not None:
                bits.append(f"室温 {vitals['temperature_c']}°C")
            if vitals.get("humidity") is not None:
                bits.append(f"湿度 {vitals['humidity']}%")
            if bits:
                line += f"（环境：{', '.join(bits)}）"
        return line
