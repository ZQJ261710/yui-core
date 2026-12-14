"""Layer-1 cloud weather plugin (Open-Meteo, explicit city or user profile city only)."""

from __future__ import annotations

import time
from collections.abc import Callable
from threading import Lock
from typing import Any, Optional

import httpx

from kernel.config import KernelConfig
from kernel.schemas import RiskLevel
from kernel.tools.base import BaseTool, ToolContext
from kernel.tools.registry import ToolRegistry

_CACHE_TTL_SEC = 1800.0
_WMO_LABELS = {
    0: "晴",
    1: "晴间多云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾",
    51: "毛毛雨",
    53: "毛毛雨",
    55: "毛毛雨",
    56: "冻毛毛雨",
    57: "冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "米雪",
    80: "阵雨",
    81: "阵雨",
    82: "阵雨",
    85: "阵雪",
    86: "阵雪",
    95: "雷阵雨",
    96: "雷阵雨",
    99: "雷阵雨",
}


class WeatherTool(BaseTool):
    name = "get_weather"
    group = "weather"
    risk = RiskLevel.SAFE
    timeout_sec = 10.0
    description = "查询指定城市（或用户资料中默认城市）的实时天气情况。"
    parameters = {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "城市名称，例如 Madrid、上海、北京"},
            "force": {"type": "boolean", "description": "是否跳过缓存强制刷新", "default": False},
        },
        "required": [],
    }

    def __init__(
        self,
        *,
        client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    ) -> None:
        self._client_factory = client_factory
        self._lock = Lock()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def summarize(self, args: dict[str, Any]) -> str:
        city = str(args.get("city") or "").strip()
        return f"查询天气：{city}" if city else "查询天气"

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _new_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(timeout=6.0)

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        city = str(args.get("city") or "").strip()
        force = bool(args.get("force", False))
        if not city:
            profile = ctx.repo.get_or_create_profile(
                ctx.user_id,
                default_persona_id=ctx.config.default_persona_id,
                default_timezone=ctx.config.timezone,
            )
            city = str(profile.get("city") or "").strip()

        if not city:
            return {
                "ok": False,
                "error": "未提供城市名称，请先告诉我你想查哪个城市的天气。",
            }

        cache_key = city.casefold()
        now = time.monotonic()
        if not force:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None and now < cached[0]:
                    return dict(cached[1])

        async with self._new_client() as client:
            geo_resp = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1, "language": "zh"},
            )
            geo_resp.raise_for_status()
            locations = (geo_resp.json() or {}).get("results") or []
            if not locations:
                return {"ok": False, "error": f"未找到城市：{city}"}
            location = locations[0]
            display_city = str(location.get("name") or city)

            forecast_resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "current": (
                        "temperature_2m,apparent_temperature,relative_humidity_2m,"
                        "weather_code,wind_speed_10m"
                    ),
                    "timezone": "auto",
                },
            )
            forecast_resp.raise_for_status()
            current = (forecast_resp.json() or {})["current"]

        weather_code = int(current["weather_code"])
        result = {
            "ok": True,
            "city": display_city,
            "condition": _WMO_LABELS.get(weather_code, "天气状况未知"),
            "weather_code": weather_code,
            "temperature_c": current.get("temperature_2m"),
            "apparent_c": current.get("apparent_temperature"),
            "humidity": current.get("relative_humidity_2m"),
            "wind_kmh": current.get("wind_speed_10m"),
            "fetched_at": time.time(),
        }

        with self._lock:
            now_set = time.monotonic()
            expired = [k for k, (exp, _) in self._cache.items() if exp <= now_set]
            for k in expired:
                del self._cache[k]
            self._cache[cache_key] = (now_set + _CACHE_TTL_SEC, dict(result))
        return result


def register(registry: ToolRegistry, _config: KernelConfig) -> None:
    registry.register(WeatherTool())
