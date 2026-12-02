import json
import math
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
USAGE_DIR = PROJECT_ROOT / "data" / "token_usage"
_lock = threading.RLock()
_COUNTS = ("requests", "prompt_tokens", "completion_tokens", "cached_tokens", "total_tokens")
_GROUPS = ("by_source", "by_model")


def _field(obj: Any, name: str) -> Any:
    try:
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    except Exception:
        return None


def _count(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def extract_usage_counts(resp: Any) -> dict[str, int]:
    usage = _field(resp, "usage")
    prompt = _count(_field(usage, "prompt_tokens"))
    completion = _count(_field(usage, "completion_tokens"))
    cached = _field(_field(usage, "prompt_tokens_details"), "cached_tokens")
    if cached is None:
        cached = _field(usage, "prompt_cache_hit_tokens")
    total = _field(usage, "total_tokens")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": _count(cached),
        "total_tokens": prompt + completion if total is None else _count(total),
    }


def _empty_totals() -> dict[str, Any]:
    return {**dict.fromkeys(_COUNTS, 0), **{group: {} for group in _GROUPS}}


def _daily_path(now: datetime) -> Path:
    return USAGE_DIR / f"{now.year:04d}" / f"{now.month:02d}" / f"{now.day:02d}.json"


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _add_counts(target: dict, counts: dict) -> None:
    for key in _COUNTS:
        target[key] = _count(target.get(key)) + _count(counts.get(key))


def _merge_totals(target: dict[str, Any], data: dict[str, Any]) -> None:
    _add_counts(target, data)
    for group in _GROUPS:
        entries = data.get(group)
        if isinstance(entries, dict):
            for name, counts in entries.items():
                if isinstance(counts, dict):
                    _add_counts(target[group].setdefault(name, {}), counts)


def record_usage(
    source: str,
    model: str,
    resp: Any = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    total_tokens: int = 0,
) -> dict[str, Any]:
    daily = _empty_totals()
    try:
        extracted = extract_usage_counts(resp)
        prompt = _count(prompt_tokens) or extracted["prompt_tokens"]
        completion = _count(completion_tokens) or extracted["completion_tokens"]
        counts = {
            "requests": 1,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": _count(cached_tokens) or extracted["cached_tokens"],
            "total_tokens": _count(total_tokens) or (
                prompt + completion if prompt_tokens or completion_tokens
                else extracted["total_tokens"]
            ),
        }
        with _lock:
            path = _daily_path(datetime.now())
            _merge_totals(daily, _read(path))
            _merge_totals(daily, {
                **counts,
                "by_source": {source: counts},
                "by_model": {model: counts},
            })
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(".tmp")
            try:
                pending.write_text(json.dumps(daily, ensure_ascii=False, indent=2), encoding="utf-8")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
    except Exception:
        # Usage bookkeeping must never interrupt the caller.
        pass
    return daily


def get_stats(
    scope: str = "day",
    pricing: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    if scope not in ("day", "month", "all"):
        raise ValueError("scope must be day, month, or all")
    day_path = _daily_path(now or datetime.now())
    month_dir = day_path.parent
    pricing = pricing or {}

    def price(key: str, default: float = 0.0) -> float:
        try:
            value = float(pricing.get(key, default))
        except (ValueError, TypeError, OverflowError):
            return default
        return max(0.0, value) if math.isfinite(value) else default

    input_rate = price("input_per_1m")
    output_rate = price("output_per_1m")
    cached_rate = price("cached_input_per_1m", input_rate)
    exchange_rate = price("usd_to_cny", 7.2) or 7.2
    currency = "USD" if str(pricing.get("currency", "")).upper() == "USD" else "CNY"
    budget = price("monthly_budget")

    def cost(counts: dict[str, Any]) -> float:
        cached = counts["cached_tokens"]
        uncached = max(0, counts["prompt_tokens"] - cached)
        return (
            uncached * input_rate + cached * cached_rate
            + counts["completion_tokens"] * output_rate
        ) / 1_000_000

    totals = _empty_totals()
    monthly = dict.fromkeys(_COUNTS, 0)
    with _lock:
        if scope == "all":
            paths = USAGE_DIR.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9].json")
        elif scope == "month" or budget:
            paths = month_dir.glob("[0-9][0-9].json")
        else:
            paths = (day_path,)
        for path in paths:
            data = _read(path)
            if scope != "day" or path == day_path:
                _merge_totals(totals, data)
            if budget and path.parent == month_dir:
                _add_counts(monthly, data)

    estimated = cost(totals)
    prompt = totals["prompt_tokens"]
    return {
        "scope": scope,
        **totals,
        "cache_hit_rate": totals["cached_tokens"] / prompt if prompt else 0.0,
        "estimated_cost": estimated,
        "estimated_cost_cny": estimated * exchange_rate if currency == "USD" else estimated,
        "estimated_cost_usd": estimated if currency == "USD" else estimated / exchange_rate,
        "currency": currency,
        "monthly_budget": budget,
        "budget_percent": 100 * cost(monthly) / budget if budget else 0.0,
    }
