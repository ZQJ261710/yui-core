<div align="center">

<h1>Yui-Core</h1>
<p>跨平台 AI 陪伴中枢 · Headless Cloud Companion Kernel (v2) & Windows Desktop Stack (v1)</p>

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![SQLite WAL](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white) ![Linux / Windows](https://img.shields.io/badge/OS-Debian%20%7C%20Windows-4C6EF5)

</div>

当前仓库处于 **v1 桌面版与 v2 无头云端内核并存**阶段：旧版 Windows 桌面端目录保持零破坏冻结，全新无头云端大脑通过标准 HTTP + WebSocket 对外提供统一陪伴、记忆、主动交互、日程与设备调度能力。

## 仓库双形态架构

| 形态 | 目录 | 定位与运行环境 |
| --- | --- | --- |
| **v2 无头云端内核（推荐）** | [`kernel/`](kernel/) · [`plugins/`](plugins/) · [`deploy/`](deploy/) · [`tests/v2_kernel/`](tests/v2_kernel/) | 绝对跨平台，无 GUI / 无桌面依赖，面向 Debian 1GB VPS（默认 `127.0.0.1:8100`，常驻内存约 60~80MB），供学习站点、Discord Bot、Live2D 前端及 ESP32 物联网节点即插即用。 |
| **v1 旧版 Windows 桌面端** | [`brain/`](brain/) · [`probe_pc/`](probe_pc/) · [`voice_discord/`](voice_discord/) · [`webui/`](webui/) | 原生 Windows 桌面探针、全局热键语音、Live2D「海边小屋」与控制台一体化服务，当前完整保留以保证向后兼容。 |

## v2 无头内核核心特性

- **单库多端隔离与共享（SQLite WAL）**：全部状态合并至 `data/yui_kernel.db`；按 `user_id` 彻底隔离记忆、对话、情绪、提醒与额度，同时同一 `user_id` 在不同 `channel`（学习网站、Discord、Live2D、硬件）间共享连续对话与情感状态。
- **三层 Prompt Cache 友好组装**：`messages[0]` 静态人设按角色字节级固定；中间历史按 8 条桶式分批截断；时间、情绪、生活轨迹、在线设备能力及客户端 `context` 仅在尾部临时拼接，严禁写入历史库。
- **结构化输出协议**：统一剥离回复中的 `[动作:...]` 标签与 DeepSeek DSML 工具泄露标签，所有接口严格返回纯文本 `reply` 与枚举 `action`（`neutral`/`happy`/`angry`/`tsundere`/`sleepy`/`shy`/`sad`/`surprised`/`thinking`/`sleep`）。
- **24/7 云端后台防烧钱熔断**：`BackgroundBudgetGuard` 对所有后台 LLM 任务（主动搭话、记忆提炼、内心评估、生活推演等）强制校验用户白名单 `YUI_BG_ALLOWED_USERS`、最近活跃窗口与每日硬上限 `YUI_BG_LLM_DAILY_LIMIT`；触发熔断时到期提醒自动降级为模板推送，不吞消息也不影响用户主动 `/v1/chat`。
- **双层可扩展插件与硬件 RPC**：
  - **第一层（云端业务插件）**：[`plugins/`](plugins/) 按 `YUI_ENABLED_PLUGINS` 动态加载、异常隔离，内置无 Key 天气、联网搜索/抓页（含 SSRF 拦截）、多源容错行情查询与 MCP/IoT 桥接模板。
  - **第二层（端侧动态能力反向调用）**：客户端/ESP32 在 `WS /v1/ws` 动态上报能力与风险等级（`safe`/`confirm`），内核通过固定路由工具 `invoke_device_action` 下发指令并等待回传，保持模型侧工具表静态不击穿前缀缓存。

## v2 本地快速启动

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

启动后验证健康状态与运行 v2 全套单元测试（含 AST 平台隔离守卫）：

```bash
curl -fsS http://127.0.0.1:8100/health
python -m unittest discover -s tests/v2_kernel -v
```

> 若在无公网下载环境启用 `python-multipart` 上传文件或本地 `edge-tts`，请额外安装 [`requirements-kernel.txt`](requirements-kernel.txt) 中注释的可选音频包。

## 文档导航 (`docs/`)

| 文档 | 内容说明 |
| --- | --- |
| [`docs/v2-deployment.md`](docs/v2-deployment.md) | **部署与运维速查**：旧库只读幂等迁移、Debian 1G VPS + systemd 安装、WAL 在线备份、人设热更新与费用/熔断排查。 |
| [`docs/v2-api-and-clients.md`](docs/v2-api-and-clients.md) | **接口与多端接入指南**：`/v1/*` HTTP 全量契约（含 SSE）、`WS /v1/ws` 鉴权与心跳保活、动态设备能力反向 RPC 及各端接入模板。 |
| [`docs/v2-plugins.md`](docs/v2-plugins.md) | **云端插件开发指南**：[`plugins/`](plugins/) 隔离机制、内置插件（`weather`/`web_search`/`market`/`mcp_bridge`）与自定义插件编写规范。 |
| [`plugins/README.md`](plugins/README.md) | 插件目录速览与契约签名说明。 |

## 目录结构

| 路径 | 职责 |
| --- | --- |
| [`kernel/app.py`](kernel/app.py) · [`kernel/__main__.py`](kernel/__main__.py) | FastAPI 应用工厂、生命周期回收、单进程启动入口与 `/health`。 |
| [`kernel/config.py`](kernel/config.py) · [`kernel/auth.py`](kernel/auth.py) · [`kernel/schemas.py`](kernel/schemas.py) | 环境变量配置、恒定时间 Bearer/WS 三模鉴权、Pydantic 请求与响应模型。 |
| [`kernel/bus.py`](kernel/bus.py) · [`kernel/scheduler.py`](kernel/scheduler.py) | `EventBus` 事件总线、Layer-2 设备 RPC 注册表、按 `user_id` 防重入与故障隔离的后台调度器。 |
| [`kernel/llm/`](kernel/llm/) | Prompt Cache 组装器、结构化动作标签与 DSML 解析器、OpenAI 兼容异步客户端。 |
| [`kernel/services/`](kernel/services/) | 聊天编排、情绪、记忆、生活推演、羁绊、内心世界、栖息地、主动交互、提醒兜底、音频转发与熔断计数。 |
| [`kernel/storage/`](kernel/storage/) | SQLite WAL 连接管理、多用户仓储与 `migrate.py` 只读幂等迁移工具。 |
| [`kernel/tools/`](kernel/tools/) | 工具抽象、注册表、确认审批流、内置 `invoke_device_action`/提醒工具与隔离插件加载器。 |
| [`plugins/`](plugins/) | Layer-1 外部云端工具插件（`weather`、`web_search`、`market`、`mcp_bridge`）。 |
| [`deploy/yui-kernel.service`](deploy/yui-kernel.service) | 适用于 1GB 内存 Debian VPS 的 systemd 单元模板。 |
| [`tests/v2_kernel/`](tests/v2_kernel/) | v2 平台隔离 AST 守卫、缓存、工具/插件、服务调度与端到端 HTTP/WS/音频集成测试。 |
| [`brain/`](brain/) · [`probe_pc/`](probe_pc/) · [`voice_discord/`](voice_discord/) · [`webui/`](webui/) | v1 旧版 Windows 桌面服务、探针、Discord 机器人与 Live2D 前端（冻结保留）。 |

## v1 旧版桌面启动与鸣谢（兼容保留）

v1 Windows 桌面端仍可通过根目录 `.env.example` 与 `.\start.bat` 启动（控制台 `http://127.0.0.1:8000`，详见旧版指南 [`SPEC.md`](SPEC.md)）：

```powershell
Copy-Item .env.example .env
.\start.bat
```

- Live2D 内置模型作者鸣谢：鲨鱼修女模型作者 いちごミルク（[Booth 4499251](https://booth.pm/zh-tw/items/4499251)）；神宫白子由神宫小铺发布（[Booth 7254041](https://booth.pm/ja/items/7254041)）。
- 隐私与仓库边界：`.env`、`.venv/`、`*.db`、`data/webui_config.json` 与个人数据默认由 `.gitignore` 忽略，禁止提交入库。
