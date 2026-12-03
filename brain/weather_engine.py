"""Current weather for companion context, with a short-lived in-memory cache."""

import threading
import time
from typing import Any

import httpx


_CACHE_TTL_SEC = 1800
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

_cache_lock = threading.Lock()
# Entries are ordered by the time of the last successful fetch.
_cache_entry: dict[tuple[str, bool], tuple[float, dict[str, Any]]] = {}


def clear_weather_cache() -> None:
    with _cache_lock:
        _cache_entry.clear()


def get_cached_weather() -> dict[str, Any] | None:
    """Return the most recently fetched weather while it is still fresh."""
    with _cache_lock:
        if _cache_entry:
            expires_at, weather = next(reversed(_cache_entry.values()))
            if time.monotonic() < expires_at:
                return weather.copy()
    return None


def _get_json(client: httpx.Client, url: str, **kwargs: Any) -> Any:
    response = client.get(url, **kwargs)
    response.raise_for_status()
    return response.json()


def get_weather(city: str = "", auto_ip: bool = True, force: bool = False) -> dict[str, Any]:
    city = city.strip()
    key = (city, bool(auto_ip))
    if not city and not auto_ip:
        return {"ok": False, "error": "未配置城市且未启用自动定位"}

    with _cache_lock:
        cached = _cache_entry.get(key)
        if not force and cached is not None and time.monotonic() < cached[0]:
            return cached[1].copy()

    try:
        with httpx.Client(timeout=6.0) as client:
            if city:
                geocoding = _get_json(
                    client,
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": city, "count": 1, "language": "zh"},
                )
                locations = geocoding.get("results")
                if not locations:
                    raise ValueError(f"未找到城市：{city}")
                location = locations[0]
                display_city = location.get("name") or city
            else:
                location = _get_json(client, "https://ipwho.is/")
                if location.get("success") is False:
                    raise ValueError(location.get("message") or "自动定位失败")
                display_city = location.get("city") or location.get("region") or "当前位置"

            forecast = _get_json(
                client,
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
            current = forecast["current"]
            weather_code = int(current["weather_code"])
            weather = {
                "ok": True,
                "city": display_city,
                "estimated": not bool(city),
                "condition": _WMO_LABELS.get(weather_code, "天气状况未知"),
                "weather_code": weather_code,
                "temperature_c": current["temperature_2m"],
                "apparent_c": current["apparent_temperature"],
                "humidity": current["relative_humidity_2m"],
                "wind_kmh": current["wind_speed_10m"],
                "fetched_at": time.time(),
            }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    with _cache_lock:
        now = time.monotonic()
        expired = [entry_key for entry_key, (expiry, _) in _cache_entry.items() if expiry <= now]
        for entry_key in expired:
            del _cache_entry[entry_key]
        _cache_entry.pop(key, None)
        _cache_entry[key] = (now + _CACHE_TTL_SEC, weather)
    return weather.copy()


def format_weather_context_block(weather: dict[str, Any] | None) -> str:
    if not weather or not weather.get("ok"):
        return ""

    location = f"当前环境天气：{weather.get('city') or '当前位置'}"
    if weather.get("estimated"):
        location += "（按网络粗略定位，不一定完全准）"

    parts = [location, weather.get("condition") or "天气状况未知"]
    temperature = weather.get("temperature_c")
    apparent = weather.get("apparent_c")
    if temperature is not None:
        temperature_text = f"气温 {temperature}°C"
        if apparent is not None:
            temperature_text += f"（体感 {apparent}°C）"
        parts.append(temperature_text)
    elif apparent is not None:
        parts.append(f"体感 {apparent}°C")
    humidity = weather.get("humidity")
    if humidity is not None:
        parts.append(f"湿度 {humidity}%")
    wind = weather.get("wind_kmh")
    if wind is not None:
        parts.append(f"风速 {wind} km/h")
    return "，".join(parts)
