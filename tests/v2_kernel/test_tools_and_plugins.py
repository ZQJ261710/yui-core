"""Tests for kernel ToolRegistry, approval workflow, plugin fault isolation, and Layer-1 plugins."""

import asyncio
import importlib.util
import tempfile
import unittest
from pathlib import Path

import httpx

from kernel.bus import EventBus
from kernel.config import PROJECT_ROOT, load_config
from kernel.schemas import RiskLevel
from kernel.storage import KernelDatabase, KernelRepository
from kernel.tools import (
    BaseTool,
    ToolContext,
    ToolRegistry,
    load_plugins,
    register_builtin_tools,
)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _SlowTool(BaseTool):
    name = "slow_tool"
    timeout_sec = 0.05

    async def execute(self, args: dict, ctx: ToolContext) -> dict:
        await asyncio.sleep(1.0)
        return {"ok": True}


class _BoomTool(BaseTool):
    name = "boom_tool"

    async def execute(self, args: dict, ctx: ToolContext) -> dict:
        raise RuntimeError("kaboom")


class TestToolsAndPlugins(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = KernelDatabase(Path(self._tmp.name) / "kernel.db")
        self.repo = KernelRepository(self.db)
        self.bus = EventBus()
        self.cfg = load_config(
            env={"YUI_TIMEZONE": "Europe/Madrid", "YUI_PLUGINS_DIR": str(PROJECT_ROOT / "plugins")},
            load_env_file=False,
        )
        self.ctx = ToolContext(
            user_id="owner",
            channel="lingyuan_study",
            persona_id="persona_e6ed39b6",
            repo=self.repo,
            bus=self.bus,
            config=self.cfg,
        )

    def tearDown(self) -> None:
        self.bus.close_all()
        self._tmp.cleanup()

    async def test_builtin_reminders_and_timeout_exception_isolation(self) -> None:
        reg = ToolRegistry()
        register_builtin_tools(reg)
        reg.register(_SlowTool())
        reg.register(_BoomTool())

        # Create, list, cancel reminder scoped by user_id
        created = await reg.execute_tool(
            "yui_create_reminder", {"title": "喝水", "delay_minutes": 15}, self.ctx
        )
        self.assertTrue(created["ok"])
        rid = created["reminder"]["id"]

        listed = await reg.execute_tool("yui_list_reminders", {}, self.ctx)
        self.assertEqual(len(listed["reminders"]), 1)

        cancelled = await reg.execute_tool("yui_cancel_reminder", {"reminder_id": rid}, self.ctx)
        self.assertTrue(cancelled["ok"])
        self.assertEqual(cancelled["reminder"]["status"], "cancelled")

        # Timeout & exception are cleanly caught and returned as dicts
        slow_res = await reg.execute_tool("slow_tool", {}, self.ctx)
        self.assertFalse(slow_res["ok"])
        self.assertEqual(slow_res["status"], "timeout")

        boom_res = await reg.execute_tool("boom_tool", {}, self.ctx)
        self.assertFalse(boom_res["ok"])
        self.assertEqual(boom_res["status"], "error")
        self.assertIn("kaboom", boom_res["error"])

    async def test_invoke_device_action_safe_and_confirm_approval_flow(self) -> None:
        reg = ToolRegistry()
        register_builtin_tools(reg)

        conn_ws = self.bus.connect_ws("owner", channel="esp32", device_id="esp_lamp")
        self.bus.devices.register_capabilities(
            conn_ws.conn_id,
            "owner",
            "esp_lamp",
            [
                {"name": "read_temp", "description": "Read sensor", "risk": "safe"},
                {"name": "relay_off", "description": "Cut power", "risk": "confirm"},
            ],
            device_name="Desk Lamp",
            device_type="esp32",
        )

        # 1. Safe capability executes immediately via WS RPC
        async def responder_safe():
            while True:
                ev = await conn_ws.queue.get()
                if ev and ev["type"] == "device_invoke":
                    self.bus.devices.resolve_invoke_result(
                        conn_ws.conn_id,
                        ev["payload"]["request_id"],
                        ok=True,
                        result={"celsius": 23.4},
                    )
                    break

        t_safe = asyncio.create_task(responder_safe())
        safe_res = await reg.execute_tool(
            "invoke_device_action",
            {"device_id": "esp_lamp", "capability": "read_temp", "arguments": {}},
            self.ctx,
        )
        await t_safe
        self.assertTrue(safe_res["ok"])
        self.assertEqual(safe_res["result"]["celsius"], 23.4)

        # 2. Confirm capability creates approval card and waits before invoking WS
        confirm_res = await reg.execute_tool(
            "invoke_device_action",
            {"device_id": "esp_lamp", "capability": "relay_off", "arguments": {}},
            self.ctx,
        )
        self.assertTrue(confirm_res["ok"])
        self.assertEqual(confirm_res["status"], "needs_confirmation")
        approval_id = confirm_res["approval_id"]

        # Verify approval_request event arrived on WS queue
        req_ev = await asyncio.wait_for(conn_ws.queue.get(), timeout=1.0)
        self.assertEqual(req_ev["type"], "approval_request")
        self.assertEqual(req_ev["payload"]["id"], approval_id)

        # Now approve it and let mock device reply
        async def responder_confirm():
            while True:
                ev = await conn_ws.queue.get()
                if ev and ev["type"] == "device_invoke":
                    self.bus.devices.resolve_invoke_result(
                        conn_ws.conn_id,
                        ev["payload"]["request_id"],
                        ok=True,
                        result={"relay": "off"},
                    )
                    break

        t_conf = asyncio.create_task(responder_confirm())
        resolved = await reg.resolve_approval(approval_id, True, self.ctx)
        await t_conf
        self.assertTrue(resolved["ok"])
        self.assertEqual(resolved["approval"]["status"], "executed")
        self.assertEqual(resolved["result"]["result"]["relay"], "off")

    async def test_fault_isolated_plugin_loader_and_real_plugins_load(self) -> None:
        # 1. Load real plugins from repo plugins/
        reg = ToolRegistry()
        register_builtin_tools(reg)
        report = load_plugins(reg, self.cfg)
        self.assertEqual(report.failed, {})
        self.assertEqual(report.loaded, ["weather", "web_search", "market"])
        self.assertIn("get_weather", reg.list_names())
        self.assertIn("web_search", reg.list_names())
        self.assertIn("web_fetch", reg.list_names())
        self.assertIn("get_market_ticker", reg.list_names())

        # 2. Broken plugins in temp dir must not prevent healthy plugin from loading
        with tempfile.TemporaryDirectory() as pdir:
            plug_root = Path(pdir)
            (plug_root / "broken_syntax.py").write_text("def register(:\n", encoding="utf-8")
            (plug_root / "broken_runtime.py").write_text(
                "def register(reg, cfg):\n    raise RuntimeError('bad plugin')\n",
                encoding="utf-8",
            )
            (plug_root / "healthy.py").write_text(
                "from kernel.tools import FunctionTool\n"
                "async def _hi(args, ctx): return {'ok': True, 'hi': 1}\n"
                "def register(reg, cfg):\n"
                "    reg.register(FunctionTool(name='healthy_ping', description='p', parameters={'type':'object','properties':{}}, handler=_hi))\n",
                encoding="utf-8",
            )
            bad_cfg = load_config(
                env={
                    "YUI_PLUGINS_DIR": str(plug_root),
                    "YUI_ENABLED_PLUGINS": "broken_syntax,broken_runtime,missing_one,healthy",
                },
                load_env_file=False,
            )
            reg2 = ToolRegistry()
            rep2 = load_plugins(reg2, bad_cfg)
            self.assertEqual(rep2.loaded, ["healthy"])
            self.assertEqual(rep2.skipped, ["missing_one"])
            self.assertIn("broken_syntax", rep2.failed)
            self.assertIn("broken_runtime", rep2.failed)
            self.assertIn("healthy_ping", reg2.list_names())

    async def test_market_plugin_multi_source_failover_and_normalization(self) -> None:
        market_mod = _load_module(PROJECT_ROOT / "plugins" / "market.py", "test_market_mod")
        self.assertEqual(market_mod.normalize_symbol("比特币"), ("BTC", "USDT"))
        self.assertEqual(market_mod.normalize_symbol("BTC-USDT"), ("BTC", "USDT"))

        # Case 1: Binance Vision 451 (geo-blocked) -> falls back to OKX
        def handler_okx(request: httpx.Request) -> httpx.Response:
            if "data-api.binance.vision" in str(request.url):
                return httpx.Response(451, json={"msg": "Restricted location"})
            if "www.okx.com" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "code": "0",
                        "data": [{"last": "95000", "open24h": "90000", "high24h": "96000", "low24h": "89000"}],
                    },
                )
            return httpx.Response(500)

        tool1 = market_mod.MarketTickerTool(
            client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler_okx))
        )
        res1 = await tool1.execute({"symbol": "比特币"}, self.ctx)
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["source"], "okx")
        self.assertEqual(res1["symbol"], "BTC/USDT")
        self.assertEqual(res1["price"], 95000.0)
        self.assertAlmostEqual(res1["change_24h_pct"], 5.56, places=2)

        # Case 2: Binance Vision 451 + OKX 503 -> falls back to Coinbase
        def handler_cb(request: httpx.Request) -> httpx.Response:
            if "data-api.binance.vision" in str(request.url):
                return httpx.Response(451)
            if "www.okx.com" in str(request.url):
                return httpx.Response(503)
            if "api.exchange.coinbase.com" in str(request.url):
                return httpx.Response(
                    200,
                    json={"last": "3200", "open": "3000", "high": "3250", "low": "2950"},
                )
            return httpx.Response(404)

        tool2 = market_mod.MarketTickerTool(
            client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler_cb))
        )
        res2 = await tool2.execute({"symbol": "ETHUSDT"}, self.ctx)
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["source"], "coinbase")
        self.assertEqual(res2["symbol"], "ETH/USD")
        self.assertEqual(res2["price"], 3200.0)

    async def test_weather_profile_city_and_web_fetch_ssrf_guard(self) -> None:
        weather_mod = _load_module(PROJECT_ROOT / "plugins" / "weather.py", "test_weather_mod")
        web_mod = _load_module(PROJECT_ROOT / "plugins" / "web_search.py", "test_web_mod")

        # Weather without city returns friendly prompt (never ipwho.is)
        w_tool = weather_mod.WeatherTool(
            client_factory=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(500)
                )
            )
        )
        no_city = await w_tool.execute({}, self.ctx)
        self.assertFalse(no_city["ok"])

        # Set user's profile city to Madrid and verify mocked Open-Meteo lookup
        self.repo.update_profile("owner", city="Madrid")

        def weather_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "geocoding-api.open-meteo.com" in url:
                return httpx.Response(
                    200,
                    json={"results": [{"name": "Madrid", "latitude": 40.4168, "longitude": -3.7038}]},
                )
            if "api.open-meteo.com" in url:
                return httpx.Response(
                    200,
                    json={
                        "current": {
                            "weather_code": 0,
                            "temperature_2m": 16.5,
                            "apparent_temperature": 15.8,
                            "relative_humidity_2m": 42,
                            "wind_speed_10m": 8.2,
                        }
                    },
                )
            return httpx.Response(404)

        w_tool2 = weather_mod.WeatherTool(
            client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(weather_handler))
        )
        w_res = await w_tool2.execute({}, self.ctx)
        self.assertTrue(w_res["ok"])
        self.assertEqual(w_res["city"], "Madrid")
        self.assertEqual(w_res["condition"], "晴")

        # WebFetch SSRF guard blocks loopback & private IPs
        f_tool = web_mod.WebFetchTool()
        for blocked in (
            "http://127.0.0.1:8100/v1/state",
            "http://localhost:8100/health",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
        ):
            with self.assertRaises(ValueError):
                await f_tool.execute({"url": blocked}, self.ctx)


if __name__ == "__main__":
    unittest.main()
