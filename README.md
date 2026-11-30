# Yui-Core

> **打破屏幕边界的跨场景 AI 陪伴中枢（Cross-Scenario AI Companion Core）**

市面上的 AI 聊天工具大多被锁死在对话框里——你不点开它，它在现实世界里就不存在。**Yui-Core** 尝试反过来重构人机陪伴的架构：**将“AI 大脑”与“终端设备”彻底解耦**。

无论你在电脑前写代码、打游戏，还是戴上耳机出门散步，所有设备共享同一个状态机、短期事件流与长期记忆库。它不是随叫随到的工具客服，而是一个知道你刚刚经历了什么、懂分寸、能跨设备自然接话的随身搭档。

---

## 核心架构

```text
[ PC 感知探针 ] ──(窗口变化 / 离座事件)──┐
                                         ▼
                               [ 中枢大脑 (FastAPI) ]
                                 ├── SQLite 状态与记忆库
                                 ├── 短期活动压缩引擎
                                 └── 主动触发与冷却策略
                                         │
                                         ▼
[ 手机 + 蓝牙耳机 ] ◄──(Discord 语音 / TTS 播报)── [ 语音触角 Bot ]
```

---

## 当前里程碑：v0.1 最小闭环

聚焦打通第一个核心跨场景体验：**“电脑桌前 → 出门耳机”无缝衔接**。

- [x] **无感状态记录**：Windows 后台轻探针按需上报应用切换与键鼠离座状态（纯文本低耗，零持续截屏）。
- [x] **离座记忆压缩**：检测到离开电脑后，自动将近期桌面活动总结为自然语言上下文。
- [x] **跨端主动破冰**：出门戴耳机进入私密 Discord 语音频道，Bot 在冷静期与时间窗口内自动生成口语化开场白并语音播报。

## 后续路线图（Roadmap）

- **v0.2 双向语音与全自动触发**：接入低延迟语音识别（STT）实现连麦对话；结合手机端自动化（快捷指令 / MacroDroid）在“断开家庭 Wi-Fi + 连上蓝牙耳机”时自动唤醒。
- **v0.3 视觉与实体延伸**：支持按需桌面截图理解；拓展桌面常驻小屏底座、智能家居环境联动及轻量化随身感知外设。

---

## 快速开始

### 环境要求
- Python 3.11+
- [FFmpeg](https://ffmpeg.org/)（需加入系统环境变量 `PATH`，用于 Discord 语音播放）
- 一个支持 OpenAI 兼容格式的大模型 API Key
- 一个已开启 `Voice` 与 `Message Content` 权限的 Discord Bot Token

### 安装与运行
```bash
# 1. 克隆仓库并安装依赖
git clone [https://github.com/](https://github.com/)<你的用户名>/yui-core.git
cd yui-core
pip install -r requirements.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 API Key 与 Discord Token

# 3. 按顺序启动三个模块（开发阶段可开三个终端）
uvicorn brain.main:app --host 127.0.0.1 --port 8000
python probe_pc/windows_probe.py
python voice_discord/bot.py
```

---

## 隐私说明
本项目涉及本地窗口标题采集，**默认所有原始日志仅存储在本地 SQLite 数据库中**，不会上传至任何第三方统计服务。`.gitignore` 已默认屏蔽数据库文件与环境变量配置。
