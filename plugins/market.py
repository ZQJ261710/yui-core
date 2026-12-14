"""Layer-1 keyless multi-source crypto market ticker plugin (VPS-friendly failover)."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from threading import Lock
from typing import Any, Optional

import httpx

from kernel.config import KernelConfig
from kernel.schemas import RiskLevel
from kernel.tools.base import BaseTool, ToolContext
from kernel.tools.registry import ToolRegistry

_LOGGER = logging.getLogger(__name__)
_CACHE_TTL_SEC = 30.0

_SYMBOL_ALIASES = {
    "比特币": "BTC",
    "大饼": "BTC",
    "BITCOIN": "BTC",
    "以太坊": "ETH",
    "以太": "ETH",
    "ETHEREUM": "ETH",
    "索拉纳": "SOL",
    "SOLANA": "SOL",
    "币安币": "BNB",
    "狗狗币": "DOGE",
    "DOGECOIN": "DOGE",
    "瑞波币": "XRP",
    "RIPPLE": "XRP",
}


def normalize_symbol(raw: str, quote: str = "USDT") -> tuple[str, str]:
    """Normalize inputs like 'btc', 'BTC-USDT', 'BTC/USDT', or '比特币' into (BASE, QUOTE)."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("symbol 不能为空")
    upper = text.upper()
    if text in _SYMBOL_ALIASES:
        return _SYMBOL_ALIASES[text], quote.upper()
    if upper in _SYMBOL_ALIASES:
        return _SYMBOL_ALIASES[upper], quote.upper()

    clean_quote = (quote or "USDT").strip().upper() or "USDT"
    if clean_quote not in {"USDT", "USD", "USDC"}:
        clean_quote = "USDT"

    for sep in ("/", "-", "_"):
        if sep in upper:
            left, right = upper.split(sep, 1)
            left = _SYMBOL_ALIASES.get(left.strip(), left.strip())
            right = right.strip() or clean_quote
            return left, right

    if len(upper) > 4 and upper.endswith(("USDT", "USDC")):
        return upper[:-4], upper[-4:]
    if len(upper) > 3 and upper.endswith("USD") and upper != "USDT":
        return upper[:-3], "USD"

    if not re.fullmatch(r"[A-Z0-9]{2,12}", upper):
        raise ValueError(f"无法识别的行情标的：{raw}")
    return upper, clean_quote


def _to_float(value: Any) -> Optional[float]:
    try:
        num = float(value)
        return num
    except (TypeError, ValueError):
        return None


class MarketTickerTool(BaseTool):
    name = "get_market_ticker"
    group = "market"
    risk = RiskLevel.SAFE
    timeout_sec = 12.0
    description = (
        "免 API Key 查询常见数字货币实时价格与 24 小时涨跌幅（支持 BTC、ETH、SOL、比特币等）。"
        "自动在多个公开行情源间回退，规避单一接口地区拦截。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "币种或交易对，例如 BTC、ETH、SOL、BTC-USDT、比特币"},
            "quote": {"type": "string", "description": "计价货币，默认 USDT", "default": "USDT"},
        },
        "required": ["symbol"],
    }

    def __init__(
        self,
        *,
        client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    ) -> None:
        self._client_factory = client_factory
        self._lock = Lock()
        self._cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

    def summarize(self, args: dict[str, Any]) -> str:
        return f"查询行情：{str(args.get('symbol') or '').strip()}"

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _new_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(
            timeout=5.0,
            headers={"User-Agent": "Yui-Core/2.0", "Accept": "application/json"},
        )

    async def _fetch_binance_vision(
        self, client: httpx.AsyncClient, base: str, quote: str
    ) -> dict[str, Any]:
        pair = f"{base}{quote}"
        resp = await client.get(
            "https://data-api.binance.vision/api/v3/ticker/24hr",
            params={"symbol": pair},
        )
        resp.raise_for_status()
        data = resp.json()
        price = _to_float(data.get("lastPrice"))
        if price is None:
            raise ValueError("Missing lastPrice in Binance Vision response")
        return {
            "ok": True,
            "symbol": f"{base}/{quote}",
            "price": price,
            "change_24h_pct": round(_to_float(data.get("priceChangePercent")) or 0.0, 2),
            "high_24h": _to_float(data.get("highPrice")),
            "low_24h": _to_float(data.get("lowPrice")),
            "source": "binance_vision",
        }

    async def _fetch_okx(
        self, client: httpx.AsyncClient, base: str, quote: str
    ) -> dict[str, Any]:
        inst_id = f"{base}-{quote}"
        resp = await client.get(
            "https://www.okx.com/api/v5/market/ticker",
            params={"instId": inst_id},
        )
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("data") or []
        if not rows:
            raise ValueError("Empty OKX ticker data")
        row = rows[0]
        last = _to_float(row.get("last"))
        if last is None:
            raise ValueError("Missing last price in OKX response")
        open_24h = _to_float(row.get("open24h"))
        change_pct = (
            round(((last - open_24h) / open_24h) * 100.0, 2)
            if open_24h and open_24h > 0
            else 0.0
        )
        return {
            "ok": True,
            "symbol": f"{base}/{quote}",
            "price": last,
            "change_24h_pct": change_pct,
            "high_24h": _to_float(row.get("high24h")),
            "low_24h": _to_float(row.get("low24h")),
            "source": "okx",
        }

    async def _fetch_coinbase(
        self, client: httpx.AsyncClient, base: str, quote: str
    ) -> dict[str, Any]:
        cb_quote = "USD" if quote == "USDT" else quote
        resp = await client.get(
            f"https://api.exchange.coinbase.com/products/{base}-{cb_quote}/stats"
        )
        resp.raise_for_status()
        data = resp.json()
        last = _to_float(data.get("last"))
        if last is None:
            raise ValueError("Missing last price in Coinbase response")
        open_24h = _to_float(data.get("open"))
        change_pct = (
            round(((last - open_24h) / open_24h) * 100.0, 2)
            if open_24h and open_24h > 0
            else 0.0
        )
        return {
            "ok": True,
            "symbol": f"{base}/{cb_quote}",
            "price": last,
            "change_24h_pct": change_pct,
            "high_24h": _to_float(data.get("high")),
            "low_24h": _to_float(data.get("low")),
            "source": "coinbase",
        }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        base, quote = normalize_symbol(
            str(args.get("symbol") or ""), str(args.get("quote") or "USDT")
        )
        cache_key = (base, quote)
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None and now < cached[0]:
                return dict(cached[1])

        errors: list[str] = []
        async with self._new_client() as client:
            for source_name, fetcher in (
                ("binance_vision", self._fetch_binance_vision),
                ("okx", self._fetch_okx),
                ("coinbase", self._fetch_coinbase),
            ):
                try:
                    result = await fetcher(client, base, quote)
                    result["fetched_at"] = time.time()
                    with self._lock:
                        self._cache[cache_key] = (time.monotonic() + _CACHE_TTL_SEC, dict(result))
                    return result
                except Exception as exc:
                    _LOGGER.warning("Market source %s failed for %s/%s: %s", source_name, base, quote, exc)
                    errors.append(f"{source_name}: {exc}")

        return {
            "ok": False,
            "symbol": f"{base}/{quote}",
            "error": f"所有行情数据源均请求失败（{' | '.join(errors)}）",
        }


def register(registry: ToolRegistry, _config: KernelConfig) -> None:
    registry.register(MarketTickerTool())
