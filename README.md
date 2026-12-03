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
| **活体情绪与自主陪伴**<br>[`emotion_engine.py`](brain/emotion_engine.py) · [`proactive_engine.py`](brain/proactive_engine.py) · [`screen_watcher.py`](brain/screen_watcher.py) | 昼夜精力曲线让角色白天精力充沛、深夜犯困。被冒犯后会生气、闹别扭，得到安抚才逐渐消气。长时间没有互动时，也会流露想念与委屈。<br>安静、平衡、活泼三档分别采用 30、10、4 分钟的搭话节奏，长静默后自动恢复，支持深夜关心（`late_night_care`）。Windows 前台窗口与键鼠空闲状态用于区分编码、游戏、视频、聊天、浏览和一般场景。同场景防抖避免切换代码项目时反复打扰，隐私窗口和忽略进程享有豁免，并可一键休眠。 |
| **零配置双向语音输入与极速 TTS**<br>[`stt.py`](brain/stt.py) · [`voice_ptt.py`](probe_pc/voice_ptt.py) · [`webui_api.py`](brain/webui_api.py) | 海边小屋与控制台在线聊天优先使用浏览器原生实时语音识别，无需 Key 即可出字幕。桌面可用 `Right Alt` 等全局热键按住说话，配有起止提示音和流水线预取播报。后端 `auto` 模式在没有云端 Key 时自动回退到 Windows 本机离线识别（`System.Speech`），也可一键配置 Groq、硅基流动、Gemini 或 OpenAI 云端识别。<br>Edge-TTS 并发合成长句，配合 48 条 LRU 缓存、`/api/tts/stream` 流式端点与分句预取播放，缩短从回复生成到开口的等待。 |
| **Live2D「海边小屋」与生命感表现**<br>[`live2d.py`](brain/live2d.py) · [`companion_fx.py`](brain/companion_fx.py) · [`webui/live2d/`](webui/live2d/) | 网页直接拖拽 `.zip` 或 `.rar` 热导入 Cubism 4 角色，可新增、覆盖已有槽位、切换角色或删除自定义角色。AI 回复中的 `[动作:开心/生气/傲娇/犯困/害羞/委屈/惊讶]` 标签会匹配 Live2D 表情，并在语音合成前剥离。睡眠模式切换至柔和夜色，周期性显示不发声的 `zzZ` 梦话。表情包内置矢量图，`data/stickers/<action>/` 下的 PNG、WebP 或 GIF 会优先使用。<br>对话直连 `/chat`，每 3 秒增量拉取主动消息与提醒。Web Audio `AnalyserNode` 驱动 `ParamMouthOpenY` 同步口型，页面也提供 PC Agent 审批卡片与纯试听模式。 |
| **多模态聊天与 Discord 视觉互通**<br>[`bot.py`](voice_discord/bot.py) · [`main.py`](brain/main.py) · [`llm.py`](brain/llm.py) | Discord 可直接发送或引用图片交给大模型识图，纯图片消息也能处理。当前模型不支持视觉时，会以纯文本说明。主动看屏与定时提醒的完整上下文写入共享历史，控制台、海边小屋和 Discord 都能承接对话。 |
| **免 Key 天气感知与 `dsh-pet` 桌宠桥接**<br>[`weather_engine.py`](brain/weather_engine.py) · [`dsh_pet_bridge.py`](probe_pc/dsh_pet_bridge.py) | 通过 Open-Meteo 和出口 IP 粗定位获取天气，也可手填城市。天气缓存 30 分钟，无需 API Key，同时用于对话环境背景和总览体征条。可在控制台一键启停开源透明桌宠 `PC2005-cloud/dsh-pet` 的桥接，通过 `/dsh-pet-7340` 的 `lock`、`broadcast`、`release` 接口实时弹窗并联动情绪动作。 |
| **Obsidian Precision Bento 驾驶舱**<br>[`webui/index.html`](webui/index.html) | 分组侧栏导航与一屏 Bento 总览舱集中展示服务状态。生命体征条显示情绪、精力、亲近、脾气与天气。五路服务配有实时滑动开关，「模型与语音」集中提供三种语音配置模式，紧凑的遥测日志终端用于查看运行动态。 |
| **桌面感知与 PC Agent**<br>[`pc_agent.py`](brain/pc_agent.py) · [`pc_tools.py`](brain/pc_tools.py) | 按需截屏识图，视觉开关在控制台与 Agent 之间双向同步。Agent 可调用桌面工具，高危操作须人工确认。支持 DeepSeek DSML 工具标签的容错恢复。 |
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
        Emotion["活体情绪 (brain/emotion_engine.py)"]
        Proactive["Proactive Engine"]
        Screen["Screen Watcher"]
        Weather["天气感知 (brain/weather_engine.py)"]
        FX["表情与动作 (brain/companion_fx.py)"]
        Memory["Memory Engine"]
        Reminder["Reminder Engine"]
        Agent["PC Agent"]
        Tokens["Token Tracker"]
        STT["语音识别 (brain/stt.py)"]
        TTS["双引擎 TTS"]
        API --- Emotion & Proactive & Screen & Weather & FX
        API --- Memory & Reminder & Agent & Tokens & STT & TTS
    end
    PC --> API
    API <--> Web["Web 控制台 (webui/index.html)"]
    API <--> Live["Live2D 海边小屋 (/live2d-test)"]
    API <--> Discord["Discord Text & Voice Bot (voice_discord/bot.py)"]
    API <--> PTT["全局热键语音输入 (probe_pc/voice_ptt.py)"]
    API --> DSH["DSH 透明桌宠桥接 (probe_pc/dsh_pet_bridge.py) · 可选"]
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

启动后访问 Web 控制台，可配置 LLM、Discord、主动陪伴与语音，并在总览启停服务。海边小屋可直接用网页麦克风和角色聊天，也可导入自定义角色。[Web 控制台](http://127.0.0.1:8000) · [Live2D「海边小屋」](http://127.0.0.1:8000/live2d-test)

### 首次初始化 Live2D 网页运行库

首次打开海边小屋时，后端从 Live2D 和 jsDelivr 下载运行库，校验 SHA-256 后缓存在 `data/live2d/runtime/`。之后可离线加载角色。如需提前下载或排查下载失败，可在仓库根目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m brain.live2d --runtime-only
```

### 手动分终端运行与单元测试

在仓库根目录打开三个已激活虚拟环境的终端，分别运行前三条命令。需要运行单元测试时，可另开终端执行最后一条。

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

### 在海边小屋导入与管理角色

点击海边小屋右上角的「导入模型」，将 `.zip` 或 `.rar` 拖入上传区，选择新增角色或覆盖已有槽位。导入后可直接切换角色，也可在网页端删除自定义角色。

### 替换已有角色

在仓库根目录执行相应命令。Windows 使用系统内置的 `tar` 读取 `.rar` 压缩包。

```powershell
.\.venv\Scripts\python.exe -m brain.live2d --id same-sister "D:\Models\Same_Sister.zip"
.\.venv\Scripts\python.exe -m brain.live2d --id kamiyahakuko "D:\Models\神宫白子.zip"
.\.venv\Scripts\python.exe -m brain.live2d --id jian "D:\Models\简__1_.rar"
```

### 导入模型与注册新角色

通过命令行手动接入模型时，按以下方式注册角色。

模型包须为 Cubism 4 格式，且包含单个 `.model3.json`。导入时会校验 `.moc3` 与贴图，口型同步依赖模型提供 `ParamMouthOpenY` 参数。注册全新的自定义角色时，先在 [`brain/live2d.py`](brain/live2d.py) 的 `MODELS` 字典新增条目，再用上面的命令格式传入 `--id <新ID>` 和模型包路径。

Git 同步 `data/live2d/models/<角色ID>/active` 指针及同一角色目录下的 `runtime/` 网页资源。角色目录中的 `source/` 原包、`data/live2d/runtime/` 网页运行库、个人配置与数据库仅保存在本地。

### 模型作者鸣谢

- 鲨鱼修女模型作者为 いちごミルク，[模型下载与使用条款](https://booth.pm/zh-tw/items/4499251)
- 神宫白子由神宫小铺发布，[模型作者页面](https://booth.pm/ja/items/7254041)

## 情绪表情包与 DSH 桌宠扩展

- 自定义表情包可按动作存放到 `data/stickers/<action>/`。把 PNG、WebP 或 GIF 放进对应的动作目录，触发该动作时会自动优先使用自定义图片，其余动作可继续使用内置矢量表情。
- 启动 `dsh-pet` 后，在 Web 控制台总览打开 DSH 桌宠桥接开关，即可接收实时弹窗与情绪联动动作。同一个开关可停止桥接。[PC2005-cloud/dsh-pet](https://github.com/PC2005-cloud/dsh-pet)

## 语音能力现状与演进

海边小屋和控制台在线聊天可通过麦克风实时转写，Windows 桌面可用全局热键按住说话。控制台「模型与语音」可配置语音识别与合成。Edge-TTS 与 Gemini TTS 为回复、主动消息和提醒提供语音输出，海边小屋同步口型，Discord 经串行队列播报。Discord 语音频道实时收音列入后续路线图。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| [`brain/`](brain/) | FastAPI 入口与控制台 API，以及主动陪伴、屏幕感知、长期记忆、提醒、PC Agent 与桌面工具、Token 追踪、语音和 Live2D 模型管理模块。 |
| [`brain/emotion_engine.py`](brain/emotion_engine.py) | 昼夜精力、情绪惯性、亲近与长静默后的情绪变化。 |
| [`brain/weather_engine.py`](brain/weather_engine.py) | 免 Key 天气查询、位置选择与缓存。 |
| [`brain/companion_fx.py`](brain/companion_fx.py) | 回复动作标签、表情包与睡眠梦话。 |
| [`brain/stt.py`](brain/stt.py) | Windows 本机离线与云端语音识别，支持 `auto` 回退。 |
| [`probe_pc/`](probe_pc/) | Windows 前台窗口与键鼠空闲探针、桌面语音和桌宠桥接。 |
| [`probe_pc/voice_ptt.py`](probe_pc/voice_ptt.py) | 全局热键录音、起止提示音与回复预取播报。 |
| [`probe_pc/dsh_pet_bridge.py`](probe_pc/dsh_pet_bridge.py) | DSH 透明桌宠的实时消息与情绪动作桥接。 |
| [`voice_discord/`](voice_discord/) | Discord 文本与图片消息处理、语音队列播放。 |
| [`webui/`](webui/) | Web 控制台与 Live2D「海边小屋」前端。 |
| [`data/live2d/`](data/live2d/) | Live2D 角色资源、活动模型指针及本地网页运行库。 |
| [`tests/`](tests/) | Live2D 模型导入与资源服务、语音 STT/PTT、活体情绪、主动引擎、提醒、天气与动作、Discord 图片聊天及 DSH 桌宠桥接的测试。 |

## 路线图 · Roadmap

- [x] **v0.1 最小闭环**：PC 无感窗口/离座探针、离座活动压缩、Discord 跨端主动语音破冰。
- [x] **v0.2 主动陪伴与桌面多模态**：三档主动策略与同场景防抖、Live2D 海边小屋实时对话与口型同步、按需桌面识图与 PC Agent 审批、定时周期提醒、双引擎 TTS 与 Token 成本治理。
- [x] **v0.3 双向语音与交互扩展**：桌面全局热键按住说话、网页麦克风直聊与流式 TTS、Live2D 网页拖拽导入与自定义角色管理、活体情绪、免 Key 天气、睡眠梦话、动作表情包与 `dsh-pet` 桌宠桥接。
- [ ] **Discord 实时连麦收音**（`discord-ext-voice-recv`）
- [ ] **随身设备与 AR 外设联动**

## 隐私与安全

- 活动日志、记忆与提醒均存储在本地 SQLite 中，不上传至第三方统计服务。
- 可配置隐私窗口标题与忽略进程列表，让命中的窗口或进程免于触发主动陪伴。
- PC Agent 的高危工具操作须经人工确认。
- `.gitignore` 默认屏蔽 `.env`、`.venv/`、数据库与个人配置文件。
