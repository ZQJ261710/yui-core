# Yui-Core v2 云端插件开发指南 (`v2-plugins`)

v2 采用**双层扩展架构**，保持 [`kernel/`](../kernel/) 绝对纯净（`tests/v2_kernel/test_platform_isolation.py` 通过 AST 守卫禁止 `kernel/` 直接 `import plugins` 或 Windows/桌面专属库）：

- **第一层（通用云端插件 · [`plugins/`](../plugins/)）**：通过文件路径动态加载，提供无状态的云端查询与桥接工具（天气、搜索、行情、外部 MCP/IoT）。
- **第二层（端侧动态能力 · `WS /v1/ws`）**：由在线客户端/ESP32 在连接时动态声明（见 [`docs/v2-api-and-clients.md`](v2-api-and-clients.md)），内核通过固定路由工具 `invoke_device_action` 调用，避免设备上下线破坏大模型 Prompt 前缀缓存。

---

## 1. 启用、配置与故障隔离原则

在 `.env` 中通过两个环境变量控制插件加载：

```dotenv
YUI_PLUGINS_DIR=plugins
YUI_ENABLED_PLUGINS=weather,web_search,market
```

- **路径加载**：启动阶段 [`kernel/tools/loader.py`](../kernel/tools/loader.py) 按 `YUI_ENABLED_PLUGINS` 顺序查找 `plugins/<name>.py` 或 `plugins/<name>/__init__.py`。
- **缓存友好**：工具表在启动时加载完毕并按工具名排序注入 OpenAI `tools`，运行期字节级固定，确保深层前缀缓存命中。新增或切换 `YUI_ENABLED_PLUGINS` 后重启 `yui-kernel` 即生效。
- **故障隔离**：单个插件语法错误、缺失可选依赖或执行超时，仅在日志记录并跳过/返回错误信息，**绝不会导致内核启动失败或主对话崩溃**；删除或禁用任意插件均不影响内核运行。

---

## 2. 内置云端插件一览

| 插件文件 | 暴露工具 | 核心说明 |
| --- | --- | --- |
| [`plugins/weather.py`](../plugins/weather.py) | `get_weather` | 基于 Open-Meteo 免 Key 查询实时天气；优先读取传入 `city` 或用户资料 `user_profiles.city`，绝不拿服务器出口 IP 猜测用户位置，内置 30 分钟缓存。 |
| [`plugins/web_search.py`](../plugins/web_search.py) | `web_search` · `web_fetch` | 纯 `httpx` 实现网页检索与正文抓取；`web_fetch` 内置严格的 **SSRF 防护**（拦截 `localhost`、内网网段、回环与链路本地地址及重定向跳转）。 |
| [`plugins/market.py`](../plugins/market.py) | `get_market_ticker` | 免 API Key 轻量行情查询，支持中文别名（如 `比特币`/`以太坊`）与 `BTC/USDT` 归一化，内置面向云机房友好的多源故障回退（Binance Vision -> OKX -> Coinbase），返回现价与 24h 涨跌幅。 |
| [`plugins/mcp_bridge.py`](../plugins/mcp_bridge.py) | （模板） | 预留外部 MCP Server 或 Home Assistant / MQTT 物联网桥接的扩展模板（默认未加入 `YUI_ENABLED_PLUGINS`）。 |

---

## 3. 编写自定义云端插件

### 3.1 入口契约

每个插件模块必须提供可调用的 `register(registry: ToolRegistry, config: KernelConfig) -> None` 函数：

- 可使用声明式异步包装类 [`FunctionTool`](../kernel/tools/base.py#L61-L91)，或继承 [`BaseTool`](../kernel/tools/base.py#L27-L59)。
- 高危操作（例如写入外部设备状态、发送外部通知）应将 `risk` 设为 `RiskLevel.CONFIRM`，内核会自动拦截并走 `tool_approvals` 审批流。
- 严格遵循无头跨平台约束，优先使用 `httpx.AsyncClient` 等异步库，避免阻塞事件循环。

### 3.2 示例：使用 `FunctionTool` 编写新插件

新建 `plugins/hello_plugin.py`：

```python
"""Example Layer-1 plugin."""

from __future__ import annotations

from typing import Any

from kernel.config import KernelConfig
from kernel.schemas import RiskLevel
from kernel.tools.base import FunctionTool, ToolContext
from kernel.tools.registry import ToolRegistry


async def _handle_echo(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    text = str(args.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "text must not be empty"}
    return {
        "ok": True,
        "user_id": ctx.user_id,
        "channel": ctx.channel,
        "echo": text,
    }


def register(registry: ToolRegistry, config: KernelConfig) -> None:
    _ = config
    registry.register(
        FunctionTool(
            name="hello_echo",
            description="Echo text back for connectivity verification.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string", "description": "Input text"}},
                "required": ["text"],
            },
            handler=_handle_echo,
            risk=RiskLevel.SAFE,
            timeout_sec=5.0,
            summarizer=lambda a: f"Echo: {str(a.get('text') or '')[:30]}",
        )
    )
```

随后在 `.env` 中启用并测试：

```dotenv
YUI_ENABLED_PLUGINS=weather,web_search,market,hello_plugin
```

### 3.3 本地验证

新增或修改插件后，建议运行工具/插件专项测试与全套验证：

```bash
python -m unittest tests.v2_kernel.test_platform_isolation tests.v2_kernel.test_tools_and_plugins -v
python -m unittest discover -s tests -v
```
