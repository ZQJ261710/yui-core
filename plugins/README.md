# Yui-Core Layer-1 Cloud Plugins

External business tools live in this directory rather than inside [`kernel/`](../kernel/), keeping the core brain platform-agnostic and fault-isolated.

For complete authoring instructions, configuration switches, and examples, see [`docs/v2-plugins.md`](../docs/v2-plugins.md).

## Plugin Contract

Each plugin module `<name>.py` (or `<name>/__init__.py`) listed in `YUI_ENABLED_PLUGINS` must expose:

```python
def register(registry: ToolRegistry, config: KernelConfig) -> None:
    registry.register(MyTool())
```

- Plugins are loaded dynamically at startup via `importlib.util.spec_from_file_location`.
- Any missing dependency, syntax error, or runtime exception during plugin load or execution is caught and isolated so the kernel never crashes.
- Built-in plugins:
  - `weather.py`: `get_weather` (Open-Meteo, explicit city or user profile city, zero server-IP guessing)
  - `web_search.py`: `web_search` & `web_fetch` (pure `httpx`, SSRF-guarded)
  - `market.py`: `get_market_ticker` (keyless multi-source failover: Binance Vision -> OKX -> Coinbase)
  - `mcp_bridge.py`: Template for external MCP servers or Home Assistant / MQTT IoT bridges
