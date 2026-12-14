<div align="center">

<h1>Yui-Core (v2)</h1>
<p>无头跨平台 AI 陪伴大脑与插件中枢 · Headless Cloud Companion Kernel</p>

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![SQLite WAL](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white) ![Linux / Windows](https://img.shields.io/badge/OS-Debian%20%7C%20Windows-4C6EF5)

</div>

Yui-Core v2 是一个极简、跨平台、无头（Headless）的云端 AI 陪伴内核，默认监听 `127.0.0.1:8100`，面向 **1GB 内存 Debian Linux VPS** 设计（单进程常驻内存约 60~80MB），通过标准 HTTP + WebSocket 为外部多端（Web 学习站点、Discord Bot、Live2D 前端、桌面探针及 ESP32 物联网设备）提供统一大脑。

> 旧版 Windows 单体桌面代码已归档至 Git 标签 `v1-archive`（`git show v1-archive` 或 `git checkout v1-archive` 可查看历史版本）。

## 核心架构与特性

- **绝对平台无关**：`kernel/` 严禁导入 Windows/GUI/桌面音频依赖（由 [`tests/v2_kernel/test_platform_isolation.py`](tests/v2_kernel/test_platform_isolation.py) AST 守卫强制保障），可直接运行在无头 Debian Python 3.11+ 环境。
- **单库多端隔离与共享（SQLite WAL）**：所有记忆、对话、情绪、提醒与用量集中存储在 `data/yui_kernel.db`；按 `user_id` 严格隔离数据，同一 `user_id` 在不同 `channel` 间共享连续记忆与情绪演进。
- **三层 Prompt Cache 友好组装**：`messages[0]` 静态人设按角色字节级固定；中间历史按 8 条桶式分批截断；时间、情绪、生活状态、新鲜活动窗口（过期桌面心跳与短期记忆自动截断）、在线设备能力与客户端瞬态 `context` 仅在尾部临时拼接，绝不写入 `chat_messages`。
- **结构化输出协议**：统一剥离回复中的 `[动作:...]` 标签与 DeepSeek DSML 工具泄露标记，接口严格返回纯文本 `reply` 与枚举 `action`（`neutral`/`happy`/`angry`/`tsundere`/`sleepy`/`shy`/`sad`/`surprised`/`thinking`/`sleep`）。
- **24/7 云端后台防烧钱熔断**：`BackgroundBudgetGuard` 对所有后台 LLM 任务强制校验用户白名单 `YUI_BG_ALLOWED_USERS`、活跃窗口与每日硬上限 `YUI_BG_LLM_DAILY_LIMIT`；触发熔断时到期提醒自动降级为模板推送，不丢提醒也不影响前台 `/v1/chat`。
- **双层扩展插件与硬件反向 RPC**：
  - **第一层（[`plugins/`](plugins/)）**：通过文件路径动态加载与异常隔离，提供无 Key 天气（Open-Meteo）、联网搜索/抓页（SSRF 防护）、多源容错行情（Binance Vision -> OKX -> Coinbase）与 MCP/IoT 桥接模板。
  - **第二层（`WS /v1/ws`）**：设备或客户端上线时动态注册专属能力与风险等级（`safe`/`confirm`），断连即下线；内核通过固定路由工具 `invoke_device_action` 调度，保持模型工具定义静态不击穿前缀缓存。

## 本地快速启动

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-kernel.txt
cp .env.kernel.example .env
# 编辑 .env，至少填写 YUI_CORE_TOKEN 与 LLM_API_KEY
.venv/bin/python -m kernel
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-kernel.txt
Copy-Item .env.kernel.example .env
# 编辑 .env，至少填写 YUI_CORE_TOKEN 与 LLM_API_KEY
.\.venv\Scripts\python.exe -m kernel
```

启动验证与运行全套测试：

```bash
curl -fsS http://127.0.0.1:8100/health
python -m unittest discover -s tests -v
```

## 文档导航 (`docs/`)

| 文档 | 内容说明 |
| --- | --- |
| [`docs/v2-deployment.md`](docs/v2-deployment.md) | **部署与运维速查**：旧库只读幂等迁移（`python -m kernel.storage.migrate`）、Debian 1G VPS + `systemd` 配置、WAL 在线备份、人设热更新与 `/v1/usage` 熔断查询。 |
| [`docs/v2-api-and-clients.md`](docs/v2-api-and-clients.md) | **接口与多端接入指南**：`/v1/*` 全量 HTTP 契约（非流式 + SSE）、`WS /v1/ws` 鉴权与心跳保活、动态设备能力注册与反向 RPC 协议、多端接入模板。 |
| [`docs/v2-plugins.md`](docs/v2-plugins.md) | **云端插件开发指南**：[`plugins/`](plugins/) 隔离原则、`YUI_ENABLED_PLUGINS` 开关、内置插件说明与自定义插件示例。 |
| [`plugins/README.md`](plugins/README.md) | 插件目录契约速览。 |

## 仓库目录结构

| 路径 | 职责 |
| --- | --- |
| [`kernel/`](kernel/) | 无头核心大脑（`app.py` / `config.py` / `auth.py` / `bus.py` / `scheduler.py` / `schemas.py` / `llm/` / `routes/` / `services/` / `storage/` / `tools/`）。 |
| [`plugins/`](plugins/) | Layer-1 云端业务插件（`weather.py`、`web_search.py`、`market.py`、`mcp_bridge.py`）。 |
| [`deploy/`](deploy/) | Debian 1GB VPS `systemd` 服务模板 [`yui-kernel.service`](deploy/yui-kernel.service)。 |
| [`docs/`](docs/) | v2 部署、多端接入与插件开发文档。 |
| [`tests/v2_kernel/`](tests/v2_kernel/) | 平台隔离 AST 守卫、缓存、工具/插件、服务调度与端到端 HTTP/WS/音频测试套件。 |
| [`requirements-kernel.txt`](requirements-kernel.txt) · [`.env.kernel.example`](.env.kernel.example) | v2 最小依赖清单与环境变量模板。 |

> `.env`、`.venv/`、`*.db` 与个人本地数据目录默认由 [`.gitignore`](.gitignore) 屏蔽，严禁提交入库。
