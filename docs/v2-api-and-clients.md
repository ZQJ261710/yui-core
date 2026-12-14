# Yui-Core v2 接口与多端接入指南 (`v2-api-and-clients`)

本文定义 v2 无头内核全部 HTTP `/v1/*` 与 WebSocket `WS /v1/ws` 契约，供 Web 学习站点、Discord 机器人、桌面探针及 ESP32/IoT 硬件接入使用。

---

## 1. 鉴权规则

- **`GET /health`**：免鉴权，返回内核就绪状态、时区、在线 WS 数量及已加载插件列表。
- **所有 `/v1/*` HTTP 接口**：必须携带请求头 `Authorization: Bearer <YUI_CORE_TOKEN>`；缺失或错误统一返回 `401`。
- **`WS /v1/ws`**：支持三种方式，优先级从高到低：
  1. 握手 Header：`Authorization: Bearer <YUI_CORE_TOKEN>`（推荐用于后端/脚本/ESP32）。
  2. 首帧 JSON：`{"type": "auth", "token": "<YUI_CORE_TOKEN>", ...}`，须在 `YUI_WS_AUTH_TIMEOUT_SEC`（默认 `10s`）内发送。
  3. Query 兼容兜底：`?token=<YUI_CORE_TOKEN>`（或 `?t=`），服务端日志会自动脱敏为 `token=***`。
  - 鉴权失败或超时以关闭码 `4401` 断开。

---

## 2. HTTP `/v1/*` 接口契约

### 2.1 对话 `POST /v1/chat`

- **请求体（含默认值）**：

```json
{
  "user_id": "owner",
  "channel": "web",
  "persona_id": null,
  "message": "刚才完成一轮高数复习，有点累了",
  "images": [],
  "context": {
    "nickname": "<CALL_NAME>",
    "current_task": "高数极限练习"
  },
  "stream": false,
  "input_is_voice": false
}
```

- `images` 可选图片数组：`[{"data_b64": "...", "mime_type": "image/png", "filename": "image.png"}]`。
- `context` 为**瞬态上下文**，仅拼接在当次模型请求的末尾消息中，**绝不落库 `chat_messages`**，也不改动静态 `System Prompt`。
- `stream: false` 返回标准 `ChatResponse`：

```json
{
  "ok": true,
  "reply": "辛苦啦，先喝口水休息五分钟再继续。",
  "action": "happy",
  "emotion": {
    "user_id": "owner",
    "persona_id": "persona_e6ed39b6",
    "energy": 78.0,
    "mood_score": 20.0,
    "loneliness": 10.0,
    "annoyance": 0.0,
    "affection": 60.0,
    "last_reason": "...",
    "updated_at": "2026-12-14T18:00:00+00:00",
    "energy_label": "精力充沛",
    "emotion_label": "平静"
  },
  "voice_hint": {
    "should_speak": false,
    "reason": "probability_skip",
    "spoken_text": "辛苦啦，先喝口水休息五分钟再继续。",
    "dual_output": true
  },
  "attachments": [],
  "pending_approvals": [],
  "tool_trace": [],
  "message_id": 101,
  "usage": {"prompt_tokens": 900, "completion_tokens": 24, "cached_tokens": 768, "total_tokens": 924}
}
```

- `action` 固定枚举：`neutral` | `happy` | `angry` | `tsundere` | `sleepy` | `shy` | `sad` | `surprised` | `thinking` | `sleep`。
- `stream: true` 返回 `text/event-stream` SSE 事件：
  - `event: action` -> `{"action": "happy"}`
  - `event: tool` -> `{"tool": "...", "status": "...", "summary": "..."}`
  - `event: delta` -> `{"text": "..."}`（已实时剥离 `[动作:...]`）
  - `event: done` -> 与非流式 `ChatResponse` 结构一致的完整 JSON。

### 2.2 上报外部事件 `POST /v1/events`

可选 Query 参数 `?inline_proactive=false`（默认异步后台评估主动搭话，保证调用端低延迟）。

```json
{
  "user_id": "owner",
  "channel": "lingyuan_study",
  "device_id": "study-web",
  "event_type": "focus_completed",
  "payload": {"task_title": "线性代数", "duration_minutes": 25},
  "timestamp": null
}
```

- 常用 `event_type`：学习工作台 `focus_completed` / `pomodoro_completed` / `task_updated` / `study_milestone`；硬件/存在感知 `presence` / `environment` / `sensor_reading`；桌面探针 `window_heartbeat` / `user_returned` / `user_left`。
- 响应：`{"ok": true, "event_id": 42, "scene": "study_focus", "habitat": {...}, "proactive": {"scheduled": true}}`。

### 2.3 高危工具审批 `POST /v1/approvals/{approval_id}`

当 `ChatResponse.pending_approvals` 非空或 WS 收到 `approval_requested` 时，可由用户回复自然语言确认词，或显式调用接口审批：

```json
{"user_id": "owner", "channel": "web", "approve": true}
```

### 2.4 状态、人设与历史接口

| 接口 | 说明 |
| --- | --- |
| `GET /v1/state?user_id=owner` | 查询用户配置、当前人设、情绪、生活状态、羁绊、栖息地、内心、在线设备、插件与后台熔断状态。 |
| `PATCH /v1/state` | 更新用户 `persona_id`、`timezone`、`city`、`sleep_mode`、`proactive_enabled`、`memory_enabled`，或执行 `reset_emotion` / `reset_life`。 |
| `GET /v1/personas` · `GET /v1/personas/{id}` | 列出所有角色或获取指定角色详情。 |
| `POST /v1/personas` | 新建角色（`id`、`name`、`system_prompt`、`description`、`life_profile`、`existence_mode`）。 |
| `PUT/PATCH /v1/personas/{id}` | 热更新角色字段或 `system_prompt`（不能为空白），下一轮 `/v1/chat` 立即生效。 |
| `DELETE /v1/personas/{id}` | 删除自定义角色（默认主角色不可删除）。 |
| `GET /v1/history?user_id=owner&limit=40` | 按 `user_id` 查询共享对话历史（可附带 `&persona_id=` 过滤）。 |
| `DELETE /v1/history?user_id=owner` | 清空指定用户对话历史。 |

### 2.5 记忆、提醒、用量与音频转发

| 接口 | 说明 |
| --- | --- |
| `GET /v1/memory?user_id=owner` | 列出记忆与统计信息（支持 `status`、`category`、`share_across_personas`）。 |
| `POST /v1/memory` · `PATCH /v1/memory/{id}` · `DELETE /v1/memory/{id}` | 创建、更新（含置顶 `status="pinned"`/归档 `"archived"`）或删除长期记忆。 |
| `POST /v1/memory/recall` | 语义/关键词混合召回记忆（`{"user_id": "owner", "query": "...", "top_k": 5}`）。 |
| `GET /v1/reminders?user_id=owner&status=pending` | 列出提醒列表。 |
| `POST /v1/reminders` | 创建提醒，支持 `delay_minutes` 或本地时间 `due_at`（`YYYY-MM-DD HH:MM` / `HH:MM`）及 `repeat_rule`（`none`/`daily`/`weekdays`/`weekly`）。 |
| `POST /v1/reminders/{id}/cancel` · `DELETE /v1/reminders/{id}` | 取消或删除提醒。 |
| `GET /v1/usage?scope=day&user_id=owner` | 查询 `scope=day\|month\|all` 用量、缓存命中、估算费用及 `background_circuit_breaker` 状态。 |
| `POST /v1/audio/stt` | 可选云端语音识别转发（支持 `multipart/form-data` `file` 或原始音频流）。受 `YUI_AUDIO_ENABLED`（未开/无 Key 返回 `503`）与 `YUI_AUDIO_MAX_UPLOAD_MB`（超限返回 `413`）保护。 |
| `POST /v1/audio/tts` | 可选云端语音合成转发，请求体 `{"text": "...", "format": "mp3\|opus\|wav", "voice": null, "provider": null}`，受 `YUI_AUDIO_MAX_TTS_CHARS`（超限 `413`）保护。 |

---

## 3. `WS /v1/ws` 实时总线与设备反向 RPC 协议

### 3.1 建连、心跳与僵尸清理

- 建连时可通过 Query 附带 `user_id`、`channel`、`device_id`、`topics`（逗号分隔，默认 `*`），或在首帧 `auth` 中一起携带。
- 鉴权成功后服务端下发 `auth_ok`（包含 `conn_id` 与 `heartbeat_interval_sec`）。
- 服务端每 `YUI_WS_HEARTBEAT_SEC`（默认 `25s`）在空闲时发送 `{"type": "ping", "ts": "..."}`；客户端可回复 `{"type": "pong"}` 或主动发 `{"type": "ping"}`。超过 `YUI_WS_IDLE_TIMEOUT_SEC`（默认 `75s`）未收到任何帧则主动以 `4408` 断开并清理在线设备能力。

### 3.2 服务端主动推送事件（Server -> Client）

统一信封：`{"type": "<event_type>", "event_id": "...", "ts": "...", "user_id": "...", "channel": "...", "payload": {...}}`。

- `proactive_message`：主动搭话消息（`payload`: `reply`, `action`, `topic_tag`, `reason`, `scene`, `message_id`）
- `reminder_fired`：到期提醒触发（`payload`: `reminder`, `reply`, `action`, `message_id`, `used_fallback`）
- `sleep_mutter`：深夜睡眠梦话（`payload`: `reply`, `action`）
- `bond_letter` / `cyber_discovery` / `cyber_journal`：心事来信与赛博自主探索记录
- `approval_requested` / `approval_resolved`：高危动作审批卡片与结果通知
- `device_invoke`：反向 RPC 调用指令

### 3.3 动态能力注册与反向 RPC（Client <-> Server）

```json
// 1. 客户端注册自身能力（也可在首帧 auth 的 capabilities 字段直接附带）
{
  "type": "register_capabilities",
  "device_id": "esp32-desk-lamp",
  "device_name": "书桌台灯",
  "device_type": "iot",
  "platform": "esp32s3",
  "capabilities": [
    {
      "name": "set_brightness",
      "description": "调节台灯亮度 0-100",
      "parameters": {"type": "object", "properties": {"level": {"type": "integer"}}, "required": ["level"]},
      "risk": "safe"
    }
  ]
}

// 2. 对话触发 invoke_device_action 后，内核经 WS 下发执行帧：
{
  "type": "device_invoke",
  "payload": {
    "request_id": "<req_uuid>",
    "device_id": "esp32-desk-lamp",
    "capability": "set_brightness",
    "arguments": {"level": 80}
  }
}

// 3. 客户端执行完毕回传结果：
{
  "type": "invoke_result",
  "request_id": "<req_uuid>",
  "ok": true,
  "result": {"brightness": 80},
  "error": ""
}
```

- `risk: "confirm"` 的设备能力在调用前会落库挂起审批并广播 `approval_requested`，用户确认后才会真正下发 `device_invoke`。
- 客户端断连后，其注册的能力会从内存注册表中立即注销，不会残留离线僵尸设备。

---

## 4. 多端接入建议模式

- **Web 学习站点（同机内网）**：后端请求 `http://127.0.0.1:8100/v1/chat` 与 `/v1/events`；仅将站点主账号映射为 `"owner"`，其他访客账号映射为 `"study_<uid>"`；请求内核失败或超时时平滑回退到直连上游 LLM，且仅扣一次用户侧额度。
- **Discord Bot**：以文本/图片触发 `POST /v1/chat`（`channel="discord"`），并保持一条 `WS /v1/ws?user_id=owner&channel=discord` 长连接接收 `proactive_message` 与 `reminder_fired` 推送至指定私信或频道。
- **ESP32 / 桌面探针**：使用 `Header` 或首帧 `auth` 建立 `WS /v1/ws` 并注册本地动作（如屏幕提示、灯光控制、PC 状态采集），同时定期或按事件触发上报 `POST /v1/events`（`sensor_reading` / `presence` / `window_heartbeat`）。
