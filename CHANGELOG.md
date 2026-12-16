# Changelog

本文档记录 Yui-Core v2 无头陪伴内核及端侧感知组件的重要里程碑变更。格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/) 与 [Semantic Versioning](https://semver.org/lang/zh-CN/) 规范。

## [Unreleased]

### Changed
- 在 [`README.md`](README.md) 中补充「连续状态机 × 桌面感知」工程级 A/B 实测对比章节与可折叠 7 天 V/E/T 数值轨迹，并同步更新仓库目录与 [`CHANGELOG.md`](CHANGELOG.md) 导航。

## [v2.1.0] - 2026-12-16

### Added（新增与体验进化）
- **轻量桌面感知闭环**：新增独立 Windows 端侧探针（[`clients/desktop_probe/`](clients/desktop_probe/)）与云端 `POST/GET /v1/perception/desktop` 接口，支持应用活动分类、专注时长累计、本地隐私关键词脱敏及内存级心跳聚合（TTL 自动过期，避免高频 SQLite 写库磨损）。
- **连续三维情感状态机**：升级 `EmotionService` 维护 `valence`（愉悦度）、`energy`（精力值）、`trust`（安全感）三维连续状态及 `cold_streak` / `conflict_active` / `friction_started_at` 惯性字段（SQLite Schema v4 平滑迁移），高安全感下形成情绪缓冲垫，消除单点标签生硬跳变。
- **睡眠精力回血与忙碌豁免**：结合用户档案时区识别夜间至上午的正常睡眠窗口（`>= 4h`），无未解决冲突时自动执行 `sleep_recovery` 回血；用户在 `coding` / `gaming` / `work` 或连续专注（`focus_minutes >= 15`）场景下发送简短回复（「嗯/好/行吧」）时命中 `busy_context_perfunctory_exempt`，免计冷落连击、不扣安全感。
- **时间跨度与离线回归感知**：对话间隔超过 `30 分钟` 时自动在动态尾部注入 `[时间间隔]` 提示；桌面探针从 TTL 离线或长时离座恢复时，在短期窗口内保留「此前离线约 X 小时」状态；对话接口同步返回轻量 `emotion_debug` 调试透视字段。
- **SQLite FTS5 多角色长期记忆**：内置基于 SQLite 原生 `fts5`（`trigram` 分词器）与 `persona_id` 强隔离的长期记忆检索，支持 1～2 字中文短词 `LIKE` 回退与特殊符号转义，零重型第三方依赖。
- **只读回放与时间机器验证工具**：新增 [`scripts/bench_emotion.py`](scripts/bench_emotion.py)，支持以 SQLite `mode=ro` + `PRAGMA query_only = ON` 只读重演真实长间隔现场（`--replay-history`），以及多剧本 7 天快进模拟（`--simulate-week`，可选 `--live-llm` 对照）。

### Changed（工程与成本守卫）
- **严格保护 Prompt Caching 前缀**：所有桌面感知、时间跨度、FTS5 长期记忆与情感行为侧写（纯自然语言定性描述，禁止注入原始浮点数或机械时间戳 `raw_float_in_profile=False`）均仅注入当次请求的动态尾部，确保静态 System Prompt 字节级一致（`static_prefix_byte_identical=True`）且不污染 `chat_messages` 历史表。
- **零额外 LLM 调用**：连续三维情感状态转移与行为侧写映射完全在本地 Python 侧确定性计算完成，不增加额外模型 API 调用开销。
- **全量回归与隔离守卫**：完整单元测试与跨平台 AST 隔离守卫全绿通过（64/64）。

### Fixed（问题修复）
- **消除桌面感知「观察者效应」**：支持聊天窗口关键词自排除，切回聊天页发消息时不再覆盖当前活动统计，并在摘要中保留切窗前最近 10～15 分钟的实质性主活动（同时过滤截图、任务切换器等瞬时噪音进程）。
- **修复睡醒误判熬夜与情绪低落**：补齐跨夜睡眠周期积分与桌面离线回归保留，解决用户凌晨睡去、睡满 8 小时午间醒来打招呼却被误判“压根没睡”并掉入低落的问题；同步添加 `ai_life_state` 3 小时时效过滤与探针离线期间主动搭话抑制。
- **修正昼夜精力锁死与时间跨度幻觉**：将白天精力目标由固定常量改造为 24 小时平滑昼夜节律曲线，解决冷落/离线分支下 `energy` 卡死的问题；在库表记录 `friction_started_at` 并以口语化真实天数（「这三天」）锚定情感侧写，杜绝高委屈状态下的跨度夸大；放缓连续短回复对 `trust` 的直接扣减。
- **修复端侧探针公网 WAF 拦截**：为 `clients/desktop_probe/` 上报请求显式设置 `User-Agent`，避免 Python `urllib` 默认 UA 在公网 HTTPS 链路触发 Cloudflare `1010` 拦截。

## [v2.0.0-alpha] - 2026-12-14

### Added
- 完成 v2 无头云端伴侣内核（`kernel/` + `plugins/`）独立架构上线：单库 SQLite WAL 多端共享与 `user_id` 隔离、双层工具/硬件反向 RPC、三层静态前缀缓存、后台防烧钱熔断、`systemd` 部署模板与旧版 v1 单体代码归档（`v1-archive`）。
