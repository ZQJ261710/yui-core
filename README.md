<div align="center">

<h1>Yui-Core</h1>
<p>打破“语音客服”交互逻辑的跨场景 AI 陪伴中枢 · Cross-Scenario AI Companion Core</p>

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Live2D Cubism 4](https://img.shields.io/badge/Live2D-Cubism%204-4C6EF5) ![Discord.py](https://img.shields.io/badge/Discord.py-5865F2?logo=discord&logoColor=white) ![Edge / Gemini TTS](https://img.shields.io/badge/TTS-Edge%20%2F%20Gemini-7C3AED) ![Windows 10/11](https://img.shields.io/badge/Windows-10%2F11-0078D4)

</div>

## 核心理念 · Why Yui-Core

Yui-Core 将「AI 大脑」与「终端设备」彻底解耦。坐在电脑前，你可以在网页里和 Live2D 角色聊天。戴上耳机出门后，也能在 Discord 接着聊。两个场景共享同一个后台大脑、实时状态与长期记忆，对话可以随你换地方。

陪伴可以从「静默共处」开始。你写代码、打游戏，或者只是坐着放空，她都可以安静待着。真正有契机时，她才自然搭话。你不必发出指令，也不必为了维持互动而一直找话说。

## 核心能力 · Feature Matrix

| 能力 | 体验与实现 |
| --- | --- |
| **自主陪伴与场景感知**<br>[`proactive_engine.py`](brain/proactive_engine.py) · [`screen_watcher.py`](brain/screen_watcher.py) | 感知 Windows 前台窗口与键鼠空闲状态，区分 `coding`、`gaming`、`video`、`chat`、`browsing`、`general` 六类场景。同场景防抖让你在不同代码项目间切换时免受反复打扰。支持安静、平衡、活泼三档策略，以及隐私窗口标题和忽略进程豁免、一键休眠。 |
| **Live2D「海边小屋」实时交互**<br>[`live2d.py`](brain/live2d.py) · [`webui/live2d/`](webui/live2d/) | 在网页中渲染 Cubism 4 模型，支持多角色热切换。对话直连 `/chat`，每 3 秒增量拉取主动消息与提醒。Web Audio `AnalyserNode` 驱动 `ParamMouthOpenY`，让口型实时跟随语音。提供 PC Agent 操作审批卡片和纯试听模式。 |
| **桌面多模态与 PC Agent**<br>[`pc_agent.py`](brain/pc_agent.py) · [`pc_tools.py`](brain/pc_tools.py) | 按需截屏识图，视觉开关在控制台与 Agent 之间双向同步。Agent 可调用桌面工具，高危操作须人工确认。支持 DeepSeek DSML 工具标签的容错恢复。 |
| **定时提醒与周期日程**<br>[`reminder_engine.py`](brain/reminder_engine.py) | 在对话中用自然语言创建提醒，也可在控制台直接设置。支持单次、每日（`daily`）、工作日（`weekdays`）和每周（`weekly`）提醒，通过 SQLite 原子触发，并在 WebUI、Live2D 与 Discord 播报。 |
| **双引擎 TTS 与 Discord 语音播报**<br>[`tts.py`](brain/tts.py) · [`voice_discord/bot.py`](voice_discord/bot.py) | 支持 Edge-TTS 和 Gemini TTS，自动将 PCM 封装为 WAV，Gemini TTS 异常时回退到 Edge-TTS。通过 FFmpeg 调整音量，Discord 使用串行播报队列和播放看门狗。 |
| **长期记忆与 Token／成本治理**<br>[`memory_engine.py`](brain/memory_engine.py) · [`token_tracker.py`](brain/token_tracker.py) | 压缩离座期间的活动并提取长期记忆。统计 Prompt Caching 缓存命中率，兼容 OpenAI 与 DeepSeek。按日、按月追踪 CNY／USD 费用和月度预算，支持在线模型探测与 API 余额查询。 |

## 系统架构

```mermaid
flowchart LR
    PC["Windows Probe (probe_pc/windows_probe.py)"]
    subgraph Core["中枢大脑 (FastAPI · brain/main.py)"]
        direction TB
        API["FastAPI"]
        Proactive["Proactive Engine"]
        Screen["Screen Watcher"]
        Memory["Memory Engine"]
        Reminder["Reminder Engine"]
        Agent["PC Agent"]
        Tokens["Token Tracker"]
        TTS["Dual TTS"]
        API --- Proactive & Screen & Memory & Reminder & Agent & Tokens & TTS
    end
    PC --> API
    API --> Web["Web 控制台 (webui/index.html)"]
    API --> Live["Live2D 海边小屋 (/live2d-test)"]
    API --> Discord["Discord Text & Voice Bot (voice_discord/bot.py)"]
```

## 快速开始 · Quick Start

### 环境要求

- Windows 10 或 11，Python 3.11+
- [FFmpeg](https://ffmpeg.org/)，加入系统 `PATH`，用于 Discord 语音播放
- 支持 OpenAI 兼容格式的大模型 API Key
- Discord Bot Token（可选）。赋予 Bot 加入语音频道（Connect）和发言（Speak）的权限，并在开发者后台开启 Message Content Intent

### Windows 一键启动

```powershell
git clone https://github.com/ZQJ261710/yui-core.git
cd yui-core
Copy-Item .env.example .env
# 编辑 .env 填入 API Key 与（可选）Discord Token，也可启动后在控制台直接保存
.\start.bat
```

启动后访问 [Web 控制台](http://127.0.0.1:8000)，可直接配置 LLM、Discord、主动陪伴与 TTS，并一键启停 Probe 与 Bot。打开 [Live2D「海边小屋」](http://127.0.0.1:8000/live2d-test) 即可进入角色互动页面。

### 首次初始化 Live2D 网页运行库

首次打开海边小屋时，后端从 Live2D 和 jsDelivr 下载运行库，校验 SHA-256 后缓存在 `data/live2d/runtime/`。之后可离线加载角色。如需提前下载或排查下载失败，可在仓库根目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m brain.live2d --runtime-only
```

### 手动分终端运行与单元测试

在仓库根目录打开三个已激活虚拟环境的终端，分别运行前三条命令。需要验证 Live2D 导入与资源服务时，可另开终端运行最后一条。

```powershell
uvicorn brain.main:app --host 127.0.0.1 --port 8000
python probe_pc/windows_probe.py
python voice_discord/bot.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Live2D 模型接入与角色管理

仓库内置三个角色资源。

| 角色 | 角色 ID |
| --- | --- |
| 鲨鱼修女 | `same-sister` |
| 神宫白子 | `kamiyahakuko` |
| 简 | `jian` |

首次打开海边小屋默认选择鲨鱼修女，浏览器会记住上次成功加载的角色。在控制台保存音色后，海边小屋下次播报或试听时会自动使用新音色。

### 替换已有角色

在仓库根目录执行相应命令。Windows 使用系统内置的 `tar` 读取 `.rar` 压缩包。

```powershell
.\.venv\Scripts\python.exe -m brain.live2d --id same-sister "D:\Models\Same_Sister.zip"
.\.venv\Scripts\python.exe -m brain.live2d --id kamiyahakuko "D:\Models\神宫白子.zip"
.\.venv\Scripts\python.exe -m brain.live2d --id jian "D:\Models\简__1_.rar"
```

### 导入模型与注册新角色

模型包须为 Cubism 4 格式，且包含单个 `.model3.json`。导入时会校验 `.moc3` 与贴图，口型同步依赖模型提供 `ParamMouthOpenY` 参数。注册全新的自定义角色时，先在 [`brain/live2d.py`](brain/live2d.py) 的 `MODELS` 字典新增条目，再用上面的命令格式传入 `--id <新ID>` 和模型包路径。

Git 同步 `data/live2d/models/<角色ID>/active` 指针及同一角色目录下的 `runtime/` 网页资源。角色目录中的 `source/` 原包、`data/live2d/runtime/` 网页运行库、个人配置与数据库仅保存在本地。

### 模型作者鸣谢

- 鲨鱼修女模型作者为 いちごミルク，[模型下载与使用条款](https://booth.pm/zh-tw/items/4499251)
- 神宫白子由神宫小铺发布，[模型作者页面](https://booth.pm/ja/items/7254041)

## 语音能力现状与演进

目前，Edge-TTS 与 Gemini TTS 提供语音输出。海边小屋通过 Web Audio 让角色口型跟随语音，Discord 通过串行队列播放回复、主动消息与提醒。

下一步将接入语音转文字（STT），让用户能通过桌面全局热键、网页麦克风和 Discord 语音频道直接开口，形成双向语音对话。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| [`brain/`](brain/) | FastAPI 入口与控制台 API，以及主动陪伴、屏幕感知、长期记忆、提醒、PC Agent 与桌面工具、Token 追踪、TTS 和 Live2D 模型管理模块。 |
| [`probe_pc/`](probe_pc/) | Windows 前台窗口与键鼠空闲探针。 |
| [`voice_discord/`](voice_discord/) | Discord 文本消息处理与语音队列播放。 |
| [`webui/`](webui/) | Web 控制台与 Live2D「海边小屋」前端。 |
| [`data/live2d/`](data/live2d/) | Live2D 角色资源、活动模型指针及本地网页运行库。 |
| [`tests/`](tests/) | Live2D 模型导入与资源服务测试。 |

## 路线图 · Roadmap

- [x] **v0.1 最小闭环**：PC 无感窗口/离座探针、离座活动压缩、Discord 跨端主动语音破冰。
- [x] **v0.2 主动陪伴与桌面多模态**：三档主动策略与同场景防抖、Live2D 海边小屋实时对话与口型同步、按需桌面识图与 PC Agent 审批、定时周期提醒、双引擎 TTS 与 Token 成本治理。
- [ ] **v0.3 双向语音与交互扩展**：桌面全局热键按住说话（Push-to-Talk）、网页端麦克风直聊、Discord 语音频道实时听写、Live2D 网页端拖拽导入自定义角色、独立桌面悬浮窗与随身外设联动。

## 隐私与安全

- 活动日志、记忆与提醒均存储在本地 SQLite 中，不上传至第三方统计服务。
- 可配置隐私窗口标题与忽略进程列表，让命中的窗口或进程免于触发主动陪伴。
- PC Agent 的高危工具操作须经人工确认。
- `.gitignore` 默认屏蔽 `.env`、`.venv/`、数据库与个人配置文件。
