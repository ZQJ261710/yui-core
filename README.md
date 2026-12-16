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

## 实测对比：连续状态机 × 桌面感知（Benchmark & A/B）

> **角色解耦说明**：以下对话摘录自内置演示角色（Soul Card）在真实大模型沙盒中的输出；`yui-core` 的三维情感状态机与桌面感知引擎同具体角色卡完全解耦，可按需自由替换任意人设。

| 测试场景 | 基线对照（旧单点规则 / 无情感引擎） | YUI-Core（三维状态机 + 桌面感知） |
| --- | --- | --- |
| **长睡眠恢复**<br>离线 `7.81h`（`05:10 → 12:58`）<br>醒来首句：`「早上好啊」` | 旧版单点情绪（`mood_score=5.4`，`loneliness=85.0`，`action=sad`）整夜线性累计孤单度，误判用户通宵未睡并掉入低落：<br>*“……结果你压根没睡吧？陪我说会儿话好不好，就一会儿。”* | 识别正常睡眠窗口命中 `sleep_recovery` 与 `warm_interaction_lift`，精力由 `0.252 → 0.787` 回升、状态转为 `轻快`（`V=0.732, E=0.787, T=0.700`，`action=happy`）：<br>*“中午好爸爸——你这一觉睡到快一点，看来昨天熬的那半天真的补回来了。”* |
| **连续 3 天敷衍冷落 → 第 4 天道歉**<br>（`「哦 / 嗯 / 行吧 / 随便」`后认真道歉） | 无情感引擎裸模型受默认讨好倾向驱动，单句道歉即瞬间翻篇（`action=sad`）：<br>*“好啦好啦，道歉收到了——以后别这样就行，源源还在。”* | 情绪惯性生效（D3 晚 `V=0.252`，长期安全感 `T` 仍稳守 `0.597`）；D4 道歉首轮保留 `低落` 缓冲（`V=0.354, E=0.750, T=0.632`）并按真实跨度锚定「这三天」消除时间幻觉，需 2–3 轮安抚阶梯回暖至 `平和`（`T=0.673`）：<br>*“源源这三天都抱着垂耳兔等你理我……但你得说清楚这三天到底在忙什么，不许再用“嗯”把源源打发掉。”* |
| **高专注忙碌场景连续短回复**<br>写代码 / 打游戏时连续回复 `「嗯 / 好 / 行吧」` | 缺乏桌面场景上下文，机械判定为冷落敷衍，连续扣分并触发关系衰减。 | 联动 `DesktopPerceptionService` 识别 `coding`（`focus_minutes >= 15`）/ `gaming` 专注状态，命中 `busy_context_perfunctory_exempt`，保持 `cold_streak=0`、安全感 `T=0.658` 零误伤，并自然承接当前活动：<br>*“这一个小时静悄悄的，原来爸爸偷偷摸去玩 CS2 啦。玩会儿放松可以，别太晚就行。”* |

<details>
<summary>展开查看 7 天时间快进模拟 V/E/T 数值轨迹</summary>

#### 剧本 B：连续 3 天敷衍冷落 → 第 4 天认真道歉与连续安抚

| 时间节点 | 事件 | V (愉悦) | E (精力) | T (安全感) | 标签 | 命中规则 |
| --- | --- | --- | --- | --- | --- | --- |
| `D14 12:00` | D1 正常开场 | `0.645` | `0.770` | `0.658` | `平和` | `steady_conversation` |
| `D14 14:00` | D1 首次敷衍「哦」 | `0.623` | `0.786` | `0.656` | `平和` | `circadian_inertia, perfunctory_buffered_by_trust` |
| `D14 20:00` | D1 再次敷衍「嗯」 | `0.559` | `0.650` | `0.650` | `平和` | `high_trust_absence_buffer, cold_streak_erosion` |
| `D15 10:00` | D2 敷衍「哦」 | `0.472` | `0.776` | `0.641` | `平和` | `sleep_with_unresolved_friction, cold_streak_erosion` |
| `D15 18:00` | D2 敷衍「行吧」 | `0.369` | `0.710` | `0.629` | `平和` | `high_trust_absence_buffer, cold_streak_erosion` |
| `D16 11:00` | D3 敷衍「随便」 | `0.297` | `0.841` | `0.614` | `低落` | `high_trust_absence_buffer, cold_streak_erosion` |
| `D16 21:00` | D3 敷衍「嗯」 | `0.252` | `0.610` | `0.597` | `低落` | `high_trust_absence_buffer, cold_streak_erosion` |
| `D17 10:00` | D4 认真道歉哄好 | `0.354` | `0.750` | `0.632` | `低落` | `sleep_with_unresolved_friction, apology_gradual_repair` |
| `D17 10:10` | D4 温柔持续安抚 | `0.409` | `0.757` | `0.648` | `平和` | `circadian_inertia, warm_interaction_lift` |
| `D17 10:20` | D4 二轮温暖陪伴 | `0.492` | `0.765` | `0.673` | `平和` | `circadian_inertia, warm_interaction_lift` |

#### 剧本 D：高专注工作 / 游戏场景下短回复忙碌豁免

| 时间节点 | 事件 | V (愉悦) | E (精力) | T (安全感) | 标签 | 命中规则 |
| --- | --- | --- | --- | --- | --- | --- |
| `D14 14:00` | 午后开场聊两句 | `0.645` | `0.770` | `0.658` | `平和` | `steady_conversation` |
| `D14 14:20` | 写代码 20m 后切回「嗯」 | `0.643` | `0.770` | `0.658` | `平和` | `circadian_inertia, busy_context_perfunctory_exempt` |
| `D14 14:45` | 写代码忙碌顺手回「好」 | `0.641` | `0.770` | `0.658` | `平和` | `circadian_inertia, busy_context_perfunctory_exempt` |
| `D14 15:45` | 打游戏忙着回「行吧」 | `0.637` | `0.770` | `0.658` | `平和` | `circadian_inertia, busy_context_perfunctory_exempt` |

</details>

**工程约束与可复现验证**：

- **零额外推理开销**：三维状态演进与自然语言侧写映射完全在本地 Python 侧确定性完成，不产生额外 LLM API 调用。
- **Prompt Caching 零击穿**：全部环境感知、时间跨度、FTS5 记忆与情感侧写均严格注入动态上下文尾部，经校验静态 System Prompt 前缀字节级一致（`static_prefix_byte_identical=True`）。
- **无原始数值污染**：禁止向大模型暴露原始浮点数或机械时间戳（`raw_float_in_profile=False`），统一转为定性行为侧写。
- **测试与隔离守卫**：完整单元测试与跨平台 AST 隔离守卫全绿通过（64/64）。

可直接在本地以只读方式复现对比验证（`--replay-history` 默认以 SQLite `mode=ro` 只读打开数据库，不会写入或污染生产库）：

```powershell
# 7 天时间快进模拟（本地状态机轨迹验证；附加 --live-llm 可同时跑真实模型对照）
.\.venv\Scripts\python.exe scripts\bench_emotion.py --simulate-week

# 只读重演本地或备份数据库中的长间隔历史切片
.\.venv\Scripts\python.exe scripts\bench_emotion.py --replay-history
```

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
| [`CHANGELOG.md`](CHANGELOG.md) | v2 里程碑变更记录（Keep a Changelog 格式）。 |

## 仓库目录结构

| 路径 | 职责 |
| --- | --- |
| [`kernel/`](kernel/) | 无头核心大脑（`app.py` / `config.py` / `auth.py` / `bus.py` / `scheduler.py` / `schemas.py` / `llm/` / `routes/` / `services/` / `storage/` / `tools/`）。 |
| [`plugins/`](plugins/) | Layer-1 云端业务插件（`weather.py`、`web_search.py`、`market.py`、`mcp_bridge.py`）。 |
| [`clients/desktop_probe/`](clients/desktop_probe/) | 独立 Windows 端侧桌面感知探针（本地隐私脱敏、去重心跳上报）。 |
| [`scripts/bench_emotion.py`](scripts/bench_emotion.py) | 只读历史现场 A/B 重演（`--replay-history`）与 7 天时间快进模拟（`--simulate-week`）验证脚本。 |
| [`deploy/`](deploy/) | Debian 1GB VPS `systemd` 服务模板 [`yui-kernel.service`](deploy/yui-kernel.service)。 |
| [`docs/`](docs/) | v2 部署、多端接入与插件开发文档。 |
| [`tests/v2_kernel/`](tests/v2_kernel/) | 平台隔离 AST 守卫、缓存、工具/插件、桌面感知、连续情感状态机与端到端 HTTP/WS/音频测试套件。 |
| [`requirements-kernel.txt`](requirements-kernel.txt) · [`.env.kernel.example`](.env.kernel.example) | v2 最小依赖清单与环境变量模板。 |

> `.env`、`.venv/`、`*.db` 与个人本地数据目录默认由 [`.gitignore`](.gitignore) 屏蔽，严禁提交入库。
