# Yui-Core v0.1 Engineering Specification

## 1. Project Goal
Build a lightweight, decoupled v0.1 prototype demonstrating cross-scenario AI companionship:
**Windows PC activity probe → FastAPI/SQLite Brain → Discord Voice Bot greeting via TTS.**

Keep every module simple, readable, and strictly scoped to v0.1. Do NOT add frontend UI, user authentication, Docker, Redis, or STT (speech-to-text) in this version.

---

## 2. Tech Stack & Constraints
- **Language:** Python 3.11+
- **Brain Server:** FastAPI, Uvicorn, SQLite (`sqlite3` stdlib), OpenAI Python SDK (`openai` with configurable `base_url` for OpenAI-compatible APIs), `pydantic`, `python-dotenv`
- **PC Probe (Windows):** `pywin32`, `psutil`, `requests`, `ctypes` (`GetLastInputInfo` for idle time)
- **Discord Voice Bot:** `discord.py[voice]`, `edge-tts`, `httpx` (requires system `FFmpeg` in PATH)

---

## 3. Directory Structure
```text
yui-core/
├── .env.example
├── .gitignore
├── README.md
├── SPEC.md
├── requirements.txt
├── brain/
│   ├── __init__.py
│   ├── main.py          # FastAPI routes & lifecycle
│   ├── db.py            # SQLite init & query helpers
│   ├── llm.py           # Summary & greeting generation
│   └── prompts.py       # Persona & restraint rules
├── probe_pc/
│   └── windows_probe.py # Active window & idle watcher
└── voice_discord/
    └── bot.py           # Discord voice listener & edge-tts player
```

---

## 4. SQLite Schema (`data/yui.db`)

### Table 1: `activity_logs`
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | INTEGER PK | Auto increment |
| `timestamp` | TEXT | ISO-8601 UTC string |
| `process_name` | TEXT | e.g., `Code.exe`, `chrome.exe` |
| `window_title` | TEXT | Foreground window title |

### Table 2: `memories`
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | INTEGER PK | Auto increment |
| `created_at` | TEXT | ISO-8601 UTC string |
| `memory_type` | TEXT | `short_term` or `long_term` |
| `content` | TEXT | 1–2 sentence natural summary |

### Table 3: `user_state` (Singleton row `id = 1`)
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | INTEGER PK | Always `1` |
| `status` | TEXT | `AT_PC` or `AWAY` |
| `last_active_at` | TEXT | Last heartbeat timestamp |
| `last_left_at` | TEXT | Last `USER_LEFT_PC` timestamp |
| `last_greeted_at` | TEXT | Last proactive voice greeting timestamp |

---

## 5. API Contract (Base URL: `http://127.0.0.1:8000`)

### `POST /pc/heartbeat`
Called by `windows_probe.py` **only when** foreground `process_name` or `window_title` changes.
- **Request JSON:**
  ```json
  {
    "process_name": "Code.exe",
    "window_title": "main.py - yui-core - Visual Studio Code",
    "timestamp": "2026-11-30T20:15:00Z"
  }
  ```
- **Behavior:** Insert into `activity_logs`, set `user_state.status = "AT_PC"`, update `last_active_at`.
- **Response:** `{"ok": true}`

### `POST /pc/event`
Called when user goes idle (> 180s) or returns from idle.
- **Request JSON:**
  ```json
  {
    "event": "USER_LEFT_PC",
    "idle_seconds": 185,
    "timestamp": "2026-11-30T20:45:00Z"
  }
  ```
  (`event` enum: `"USER_LEFT_PC"` | `"USER_RETURNED_PC"`)
- **Behavior:**
  - If `USER_LEFT_PC`: set `status = "AWAY"`, update `last_left_at`. Query last 60 minutes of `activity_logs`; if non-empty, call LLM to summarize into 1–2 casual sentences and store as `short_term` memory.
  - If `USER_RETURNED_PC`: set `status = "AT_PC"`, update `last_active_at`.
- **Response:** `{"ok": true, "summary": "..."}`

### `POST /voice/greet`
Called by Discord Bot when the target user joins the configured voice channel.
- **Request JSON:**
  ```json
  {
    "channel_name": "private-room",
    "timestamp": "2026-11-30T20:52:00Z"
  }
  ```
- **Decision & Cooldown Logic:**
  1. If `last_greeted_at` is within **10 minutes** (`COOLDOWN_MINUTES = 10`), return `{"should_speak": false, "reason": "cooldown", "text": ""}`.
  2. Fetch the latest `short_term` memory (if within the last 60 minutes) and recent `activity_logs` (fallback if user left PC abruptly without triggering idle yet).
  3. Generate greeting text via LLM, update `last_greeted_at`, and return:
  ```json
  {
    "should_speak": true,
    "reason": "ok",
    "text": "刚才写代码折腾那么久，总算肯出门透口气啦？"
  }
  ```

---

## 6. Module Specific Requirements

### `probe_pc/windows_probe.py`
- Poll every 5 seconds.
- Deduplicate: only send `/pc/heartbeat` when `(process_name, window_title)` differs from the previous sent state.
- Privacy filter: skip or mask titles containing keywords from a configurable `PRIVACY_BLOCKLIST` (e.g., `["Incognito", "InPrivate", "1Password", "Bitwarden"]`).
- Idle detection: use `ctypes.windll.user32.GetLastInputInfo`. Trigger `USER_LEFT_PC` once when idle >= 180s; trigger `USER_RETURNED_PC` once when idle drops back < 10s.
- Fault tolerance: if Brain server is unreachable, log a warning and keep running without crashing.

### `voice_discord/bot.py`
- Listen to `on_voice_state_update`.
- Trigger only when `member.id == TARGET_USER_ID` and the user newly joins a voice channel (`before.channel is None and after.channel is not None`).
- Call `POST /voice/greet`. If `should_speak` is `true`:
  1. Join `after.channel` (if not already connected).
  2. Synthesize `text` into a temporary `.mp3` file using `edge-tts` (configurable voice, default e.g. `zh-CN-XiaoyiNeural`).
  3. Play audio via `discord.FFmpegPCMAudio` and clean up the temp file after playback finishes.

---

## 7. Persona & Prompt Rules (`brain/prompts.py`)
- **Tone:** Warm, slightly playful, observant companion (like a close friend sitting beside you, NOT a polite AI assistant).
- **Strict Bans:**
  - NEVER say customer-service phrases ("你好，有什么可以帮您", "好的，我明白了", "作为AI").
  - NEVER recite raw process names, file paths, or exact timestamps like a surveillance log (Bad: "你20:15用了Code.exe"; Good: "刚才盯着代码死磕那么久").
- **Length Limit:** Spoken greeting MUST be 1–2 natural Chinese sentences (under 45 characters), suitable for direct TTS playback.