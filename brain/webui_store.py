import json
import math
import os
import re
import secrets
import socket
import uuid
from pathlib import Path
from threading import RLock
from typing import Any

from brain import voice_policy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = DATA_DIR / "webui_config.json"
ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_TTS_VOICE = "zh-CN-XiaoyiNeural"
_config_lock = RLock()

LLM_KEY_CANDIDATES = {
    "api_key": ("LLM_API_KEY", "OPENAI_API_KEY", "API_KEY"),
    "base_url": ("LLM_BASE_URL", "OPENAI_BASE_URL", "BASE_URL"),
    "model": ("LLM_MODEL", "OPENAI_MODEL", "MODEL"),
}
AUX_LLM_DEFAULTS = {
    "aux_model": "",
    "aux_base_url": "",
    "aux_api_key": "",
}
LLM_FALLBACK_DEFAULTS = {
    "auto_fallback": True,
    "fallback_models": [],
    "fallback_cooldown_sec": 300,
}
LLM_PRICING_DEFAULTS = {
    "currency": "CNY",
    "input_per_1m": 2.0,
    "output_per_1m": 8.0,
    "cached_input_per_1m": 0.2,
    "usd_to_cny": 7.2,
    "monthly_budget": 50.0,
}
TTS_DEFAULTS = {
    "voice": DEFAULT_TTS_VOICE,
    "provider": "edge",
    "gemini_api_key": "",
    "gemini_voice": "Aoede",
    "gemini_model": "gemini-2.5-flash-preview-tts",
    "qwen_api_key": "",
    "qwen_model": "qwen-audio-3.1-tts-flash",
    "qwen_voice": "anxiaolan_v3.1",
    "qwen_speech_rate": 1.1,
    "volume": 100,
    "max_seconds": 25,
}
VOICE_DEFAULTS = {
    "stt_provider": "auto",
    "stt_base_url": "",
    "stt_api_key": "",
    "stt_model": "whisper-1",
    "stt_language": "zh",
    "web_browser_stt": True,
    "gemini_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    "ptt_enabled": False,
    "ptt_auto_start": False,
    "ptt_hotkey": "right_alt",
    "ptt_play_reply": True,
    "ptt_sample_rate": 16000,
}
SCREEN_WATCH_DEFAULTS = {
    "enabled": False,
    "cooldown_sec": 180,
    "use_vision": True,
    "sleep_mode": False,
    "self_immune_keywords": "Yui Core,yui-core,127.0.0.1:8000,localhost:8000",
    "ignore_processes": "Taskmgr.exe,LockApp.exe,SearchHost.exe,ShellExperienceHost.exe",
}
PROACTIVE_DEFAULTS = {
    "enabled": True,
    "frequency": "balanced",
    "min_cooldown_sec": 600,
    "dwell_sec": 45,
    "max_unanswered": 2,
    "min_silence_after_chat_sec": 180,
    "use_vision": True,
    "deliver_discord_text": True,
    "deliver_discord_voice": True,
    "triggers": {
        "activity_shift": True,
        "deep_focus": True,
        "returned_pc": True,
        "idle_impulse": True,
        "scene_interest": True,
        "daily_ritual": True,
        "memory_followup": True,
    },
}
_PROACTIVE_COOLDOWN_PRESETS = {"quiet": 1800, "balanced": 600, "lively": 240}

WEATHER_DEFAULTS = {
    "enabled": True,
    "city": "",
    "auto_ip": True,
}
COMPANION_FX_DEFAULTS = {
    "stickers_enabled": True,
    "sleep_mutter_enabled": True,
}
DSH_PET_DEFAULTS = {
    "enabled": False,
    "auto_start": False,
    "base_url": "http://127.0.0.1:7340",
    "pet": "",
    "use_lock": True,
    "speak": False,
}
SYNC_DEFAULTS = {
    "enabled": False,
    "host": "0.0.0.0",
    "port": 8000,
    "public_url": "",
    "master_token": "",
    "local_device_name": "",
    "allow_remote_pc_tools": False,
}


def build_probe_env(cfg: dict[str, Any]) -> dict[str, str]:
    sync = _normalize_sync_config(cfg.get("sync"))
    env = {
        "YUI_DEVICE_ID": f"pc_{socket.gethostname().lower()}",
        "YUI_DEVICE_NAME": sync["local_device_name"],
    }
    if sync["master_token"]:
        env["YUI_DEVICE_TOKEN"] = sync["master_token"]
    return env


def _tts_env_name(key: str) -> str:
    return f"TTS_{key.upper()}"


def _normalize_tts_voice(voice: Any) -> str:
    return (voice.strip() if isinstance(voice, str) else "") or DEFAULT_TTS_VOICE


def _normalize_qwen_speech_rate(value: Any) -> float:
    try:
        rate = float(value)
    except (TypeError, ValueError, OverflowError):
        return TTS_DEFAULTS["qwen_speech_rate"]
    if math.isnan(rate):
        return TTS_DEFAULTS["qwen_speech_rate"]
    return min(2.0, max(0.5, rate))


def _normalize_tts_config(saved: Any) -> dict[str, Any]:
    tts = _deep_merge(TTS_DEFAULTS, saved) if isinstance(saved, dict) else dict(TTS_DEFAULTS)
    for key in ("qwen_api_key", "qwen_model", "qwen_voice"):
        value = tts[key]
        tts[key] = (value.strip() if isinstance(value, str) else "") or TTS_DEFAULTS[key]
    tts["qwen_speech_rate"] = _normalize_qwen_speech_rate(tts["qwen_speech_rate"])
    return tts


def build_tts_env(cfg: dict[str, Any]) -> dict[str, str]:
    tts = _normalize_tts_config(cfg.get("tts"))
    env = {_tts_env_name(key): str(tts[key]) for key in TTS_DEFAULTS}
    env["TTS_VOICE"] = _normalize_tts_voice(tts.get("voice"))
    llm = cfg.get("llm")
    if not tts["qwen_api_key"] and isinstance(llm, dict):
        base_url = str(llm.get("base_url") or "").casefold()
        if "dashscope.aliyuncs.com" in base_url:
            env["TTS_QWEN_API_KEY"] = str(llm.get("api_key") or "").strip()
    smart_voice = _normalize_smart_voice_config(cfg.get("smart_voice"))
    env["SMART_VOICE_ENABLED"] = "1" if smart_voice["enabled"] else "0"
    env["SMART_VOICE_DUAL_OUTPUT"] = "1" if smart_voice["dual_output"] else "0"
    return env


def build_voice_env(cfg: dict[str, Any]) -> dict[str, str]:
    voice = _normalize_voice_config(cfg.get("voice"))
    return {
        "VOICE_PTT_HOTKEY": voice["ptt_hotkey"],
        "VOICE_PTT_PLAY_REPLY": "1" if voice["ptt_play_reply"] else "0",
        "VOICE_PTT_SAMPLE_RATE": str(voice["ptt_sample_rate"]),
    }


def build_proactive_env(cfg: dict[str, Any]) -> dict[str, str]:
    proactive = cfg.get("proactive")
    if not isinstance(proactive, dict):
        proactive = {}
    return {
        "DISCORD_PROACTIVE_TEXT": "1" if proactive.get("deliver_discord_text", True) else "0",
        "DISCORD_PROACTIVE_VOICE": "1" if proactive.get("deliver_discord_voice", True) else "0",
    }


def build_dsh_pet_env(cfg: dict[str, Any]) -> dict[str, str]:
    dsh_pet = _normalize_dsh_pet_config(cfg.get("dsh_pet"))
    return {
        "DSH_PET_BASE_URL": dsh_pet["base_url"],
        "DSH_PET_NAME": dsh_pet["pet"],
        "DSH_PET_USE_LOCK": "1" if dsh_pet["use_lock"] else "0",
        "DSH_PET_SPEAK": "1" if dsh_pet["speak"] else "0",
    }


def _read_env_file() -> dict[str, str]:
    result: dict[str, str] = {}
    if not ENV_PATH.exists():
        return result
    for raw_line in ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        result[key] = val
    return result


def _detect_env_key(env_map: dict[str, str], candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in env_map:
            return name
    for name in candidates:
        if name in os.environ:
            return name
    return candidates[0]


def _default_config() -> dict[str, Any]:
    env_map = _read_env_file()

    api_key_name = _detect_env_key(env_map, LLM_KEY_CANDIDATES["api_key"])
    base_url_name = _detect_env_key(env_map, LLM_KEY_CANDIDATES["base_url"])
    model_name = _detect_env_key(env_map, LLM_KEY_CANDIDATES["model"])

    def pick(key: str, default: str = "") -> str:
        return env_map.get(key, os.getenv(key, default)).strip()

    tts = {}
    for key, default in TTS_DEFAULTS.items():
        value = pick(_tts_env_name(key), str(default))
        if isinstance(default, int):
            try:
                value = int(value)
            except ValueError:
                value = default
        tts[key] = value
    tts["voice"] = _normalize_tts_voice(tts["voice"])

    default_persona_id = "default_yui"
    return {
        "active_persona_id": default_persona_id,
        "personas": [
            {
                "id": default_persona_id,
                "name": "Yui（默认）",
                "description": "默认语音陪伴人设，可在右侧直接替换成你写好的 System Prompt",
                "system_prompt": (
                    "你是 Yui，一个生活在用户电脑、手机和耳机里的数字生命陪伴搭档（就像《刀剑神域》里的结衣一样）。"
                    "你温暖、敏锐、有一点小俏皮，能感知电脑状态与时间流逝，像亲近的电子家人一样自然接话，不带客服腔，也不编造不存在的实体生活。"
                ),
                "life_profile": "",
                "existence_mode": "digital_ai",
            }
        ],
        "life": {
            "enabled": True,
            "interval_minutes": 60,
        },
        "llm": {
            "base_url": pick(base_url_name, "https://api.openai.com/v1"),
            "api_key": pick(api_key_name, ""),
            "model": pick(model_name, "gpt-4o-mini"),
            **AUX_LLM_DEFAULTS,
            **{
                k: list(v) if isinstance(v, list) else v
                for k, v in LLM_FALLBACK_DEFAULTS.items()
            },
            "timeout_sec": 45,
            "pricing": dict(LLM_PRICING_DEFAULTS),
            "env_keys": {
                "base_url": base_url_name,
                "api_key": api_key_name,
                "model": model_name,
            },
        },
        "tts": _normalize_tts_config(tts),
        "smart_voice": _normalize_smart_voice_config({
            "enabled": pick("SMART_VOICE_ENABLED"),
            "dual_output": pick("SMART_VOICE_DUAL_OUTPUT"),
        }),
        "voice": dict(VOICE_DEFAULTS),
        "discord": {
            "bot_token": pick("DISCORD_BOT_TOKEN", ""),
            "target_user_id": pick("TARGET_USER_ID", ""),
            "brain_base_url": pick("BRAIN_BASE_URL", "http://127.0.0.1:8000"),
            "chat_channel_ids": pick("DISCORD_CHAT_CHANNEL_IDS", ""),
            "auto_start": True,
        },
        "probe": {
            "idle_sec": 15,
            "cooldown_minutes": 10,
            "auto_start": True,
            "screen_watch": dict(SCREEN_WATCH_DEFAULTS),
        },
        "proactive": _deep_merge({}, PROACTIVE_DEFAULTS),
        "weather": dict(WEATHER_DEFAULTS),
        "companion_fx": dict(COMPANION_FX_DEFAULTS),
        "dsh_pet": dict(DSH_PET_DEFAULTS),
        "sync": _normalize_sync_config(None),
        "memory": {
            "enabled": True,
            "share_across_personas": False,
            "extract_every_messages": 10,
            "recall_top_k": 5,
        },
        "agent": {
            "enabled": True,
            "auth_mode": "tiered",
            "vision_enabled": True,
            "allowed_dirs": "",
            "groups": {
                "system": True,
                "files": True,
                "shell": True,
                "vision": True,
                "gui": True,
                "web": True,
            },
        },
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _normalize_config_section(defaults: dict[str, Any], saved: Any) -> dict[str, Any]:
    section = _deep_merge(defaults, saved) if isinstance(saved, dict) else dict(defaults)
    for key, default in defaults.items():
        value = section[key]
        if isinstance(default, bool):
            flag = str(value).strip().lower()
            if flag in ("1", "true", "yes", "on"):
                section[key] = True
            elif flag in ("0", "false", "no", "off"):
                section[key] = False
            else:
                section[key] = default
        elif isinstance(default, str):
            section[key] = value.strip() if isinstance(value, str) else default
    return section


def _normalize_dsh_pet_config(saved: Any) -> dict[str, Any]:
    dsh_pet = _normalize_config_section(DSH_PET_DEFAULTS, saved)
    dsh_pet["base_url"] = dsh_pet["base_url"].rstrip("/") or DSH_PET_DEFAULTS["base_url"]
    return dsh_pet


def _normalize_smart_voice_config(saved: Any) -> dict[str, Any]:
    defaults = voice_policy.SMART_VOICE_DEFAULTS
    smart_voice = _normalize_config_section(defaults, saved)
    for key in ("random_probability", "emotion_probability"):
        try:
            value = float(smart_voice[key])
        except (TypeError, ValueError, OverflowError):
            value = defaults[key]
        smart_voice[key] = defaults[key] if math.isnan(value) else min(1.0, max(0.0, value))
    for key in ("cooldown_seconds", "min_chars", "max_chars"):
        try:
            value = int(smart_voice[key])
        except (TypeError, ValueError, OverflowError):
            value = defaults[key]
        smart_voice[key] = max(0, value)
    smart_voice["max_chars"] = max(smart_voice["min_chars"], smart_voice["max_chars"])
    return smart_voice


def _normalize_sync_config(saved: Any) -> dict[str, Any]:
    sync = _normalize_config_section(SYNC_DEFAULTS, saved)
    sync["host"] = sync["host"] or ("0.0.0.0" if sync["enabled"] else "127.0.0.1")
    sync["local_device_name"] = sync["local_device_name"] or socket.gethostname()
    try:
        port = int(sync["port"])
    except (TypeError, ValueError, OverflowError):
        port = SYNC_DEFAULTS["port"]
    sync["port"] = min(65535, max(1, port))
    return sync


def _normalize_voice_config(saved: Any) -> dict[str, Any]:
    voice = _deep_merge(VOICE_DEFAULTS, saved) if isinstance(saved, dict) else dict(VOICE_DEFAULTS)
    for key, default in VOICE_DEFAULTS.items():
        if isinstance(default, str):
            value = voice[key]
            voice[key] = value.strip() if isinstance(value, str) else default

    provider = voice["stt_provider"].lower()
    voice["stt_provider"] = (
        provider if provider in ("auto", "windows", "gemini", "openai") else VOICE_DEFAULTS["stt_provider"]
    )
    voice["ptt_hotkey"] = voice["ptt_hotkey"] or VOICE_DEFAULTS["ptt_hotkey"]

    for key in ("web_browser_stt", "ptt_enabled", "ptt_auto_start", "ptt_play_reply"):
        value = str(voice[key]).strip().lower()
        if value in ("1", "true", "yes", "on"):
            voice[key] = True
        elif value in ("0", "false", "no", "off"):
            voice[key] = False
        else:
            voice[key] = VOICE_DEFAULTS[key]

    try:
        sample_rate = int(voice["ptt_sample_rate"])
    except (TypeError, ValueError, OverflowError):
        sample_rate = VOICE_DEFAULTS["ptt_sample_rate"]
    voice["ptt_sample_rate"] = min(48000, max(8000, sample_rate))
    return voice


def _format_env_value(value: str) -> str:
    clean = str(value).replace("\r", "").replace("\n", "")
    if re.search(r'[\s#"\']', clean):
        escaped = clean.replace('"', '\\"')
        return f'"{escaped}"'
    return clean


def _sync_to_env_file(cfg: dict[str, Any]) -> None:
    env_keys = cfg.get("llm", {}).get("env_keys", {})
    updates = {
        env_keys.get("base_url", "LLM_BASE_URL"): cfg["llm"].get("base_url", ""),
        env_keys.get("api_key", "LLM_API_KEY"): cfg["llm"].get("api_key", ""),
        env_keys.get("model", "LLM_MODEL"): cfg["llm"].get("model", ""),
        **build_tts_env(cfg),
        "DISCORD_BOT_TOKEN": cfg["discord"].get("bot_token", ""),
        "TARGET_USER_ID": str(cfg["discord"].get("target_user_id", "")),
        "BRAIN_BASE_URL": cfg["discord"].get("brain_base_url", "http://127.0.0.1:8000"),
        "DISCORD_CHAT_CHANNEL_IDS": str(cfg["discord"].get("chat_channel_ids", "")),
    }

    for k, v in updates.items():
        os.environ[k] = str(v)

    lines = (
        ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ENV_PATH.exists()
        else []
    )
    remaining = dict(updates)
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in remaining:
            new_lines.append(f"{key}={_format_env_value(remaining.pop(key))}")
        else:
            new_lines.append(line)

    for key, val in remaining.items():
        if val != "":
            new_lines.append(f"{key}={_format_env_value(val)}")

    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def load_config() -> dict[str, Any]:
    with _config_lock:
        return _load_config()


def _normalize_fallback_models(raw: Any) -> list[str]:
    if isinstance(raw, str):
        items = re.split(r"[\s,;，]+", raw.strip())
    elif isinstance(raw, list):
        items = [str(item).strip() for item in raw]
    else:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def _normalize_llm_config(saved: Any) -> dict[str, Any]:
    defaults = {
        **AUX_LLM_DEFAULTS,
        "auto_fallback": LLM_FALLBACK_DEFAULTS["auto_fallback"],
        "fallback_models": [],
        "fallback_cooldown_sec": LLM_FALLBACK_DEFAULTS["fallback_cooldown_sec"],
    }
    llm = _deep_merge(defaults, saved) if isinstance(saved, dict) else dict(defaults)
    for key in AUX_LLM_DEFAULTS:
        val = llm.get(key)
        llm[key] = val.strip() if isinstance(val, str) else ""
    auto_val = str(llm.get("auto_fallback", True)).strip().lower()
    if auto_val in ("0", "false", "no", "off"):
        llm["auto_fallback"] = False
    elif auto_val in ("1", "true", "yes", "on"):
        llm["auto_fallback"] = True
    else:
        llm["auto_fallback"] = True
    llm["fallback_models"] = _normalize_fallback_models(llm.get("fallback_models"))
    try:
        cooldown = int(llm.get("fallback_cooldown_sec", LLM_FALLBACK_DEFAULTS["fallback_cooldown_sec"]))
    except (TypeError, ValueError, OverflowError):
        cooldown = LLM_FALLBACK_DEFAULTS["fallback_cooldown_sec"]
    llm["fallback_cooldown_sec"] = min(7200, max(30, cooldown))
    return llm


def _load_config() -> dict[str, Any]:
    defaults = _default_config()
    if not CONFIG_PATH.exists():
        save_config(defaults, sync_env=False)
        return defaults
    try:
        saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        proactive = saved.get("proactive")
        if isinstance(proactive, dict):
            # An omitted cooldown uses the frequency preset, even after merging defaults.
            proactive.setdefault("min_cooldown_sec", 0)
        cfg = _deep_merge(defaults, saved)
        cfg["llm"] = _normalize_llm_config(cfg.get("llm"))
        cfg["tts"] = _normalize_tts_config(cfg.get("tts"))
        cfg["smart_voice"] = _normalize_smart_voice_config(cfg.get("smart_voice"))
        cfg["voice"] = _normalize_voice_config(cfg.get("voice"))
        cfg["weather"] = _normalize_config_section(WEATHER_DEFAULTS, cfg.get("weather"))
        cfg["companion_fx"] = _normalize_config_section(COMPANION_FX_DEFAULTS, cfg.get("companion_fx"))
        cfg["dsh_pet"] = _normalize_dsh_pet_config(cfg.get("dsh_pet"))
        cfg["sync"] = _normalize_sync_config(cfg.get("sync"))
    except Exception:
        return defaults
    if not cfg.get("personas"):
        cfg["personas"] = defaults["personas"]
        cfg["active_persona_id"] = defaults["active_persona_id"]
    if cfg["sync"]["enabled"] and not cfg["sync"]["master_token"]:
        save_config(cfg, sync_env=False)
    return cfg


def save_config(cfg: dict[str, Any], sync_env: bool = True) -> dict[str, Any]:
    if "llm" in cfg:
        cfg["llm"] = _normalize_llm_config(cfg["llm"])
    if "tts" in cfg:
        cfg["tts"] = _normalize_tts_config(cfg["tts"])
    cfg["smart_voice"] = _normalize_smart_voice_config(cfg.get("smart_voice"))
    cfg["voice"] = _normalize_voice_config(cfg.get("voice"))
    cfg["weather"] = _normalize_config_section(WEATHER_DEFAULTS, cfg.get("weather"))
    cfg["companion_fx"] = _normalize_config_section(COMPANION_FX_DEFAULTS, cfg.get("companion_fx"))
    cfg["dsh_pet"] = _normalize_dsh_pet_config(cfg.get("dsh_pet"))
    cfg["sync"] = _normalize_sync_config(cfg.get("sync"))
    with _config_lock:
        if not cfg["sync"]["master_token"] and (cfg["sync"]["enabled"] or not CONFIG_PATH.exists()):
            cfg["sync"]["master_token"] = f"yui_master_{secrets.token_hex(12)}"
        CONFIG_PATH.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if sync_env:
            _sync_to_env_file(cfg)
    return cfg


def ensure_sync_master_token() -> str:
    with _config_lock:
        cfg = load_config()
        if not cfg["sync"]["master_token"]:
            cfg["sync"]["master_token"] = f"yui_master_{secrets.token_hex(12)}"
            save_config(cfg, sync_env=False)
        return cfg["sync"]["master_token"]


def get_sync_config() -> dict[str, Any]:
    return load_config()["sync"]


def get_active_persona() -> dict[str, Any]:
    cfg = load_config()
    active_id = cfg.get("active_persona_id")
    chosen = cfg["personas"][0]
    for p in cfg.get("personas", []):
        if p.get("id") == active_id:
            chosen = p
            break
    mode = str(chosen.get("existence_mode") or "digital_ai").strip().lower()
    chosen["existence_mode"] = mode if mode in ("digital_ai", "roleplay") else "digital_ai"
    return chosen


def get_active_system_prompt(fallback: str = "") -> str:
    persona = get_active_persona()
    prompt = str(persona.get("system_prompt", "")).strip()
    return prompt or fallback


def get_cooldown_minutes(fallback: int = 10) -> int:
    cfg = load_config()
    try:
        return max(0, int(cfg.get("probe", {}).get("cooldown_minutes", fallback)))
    except (TypeError, ValueError):
        return fallback


def get_llm_timeout(fallback: float = 45.0) -> float:
    try:
        timeout = float(load_config()["llm"].get("timeout_sec", fallback))
    except (AttributeError, TypeError, ValueError, OverflowError):
        timeout = fallback
    if not math.isfinite(timeout):
        timeout = fallback
    return min(300.0, max(10.0, timeout))


def get_aux_llm_config() -> dict[str, str]:
    llm = load_config()["llm"]
    return {
        "aux_model": llm["aux_model"],
        "aux_base_url": (
            llm["aux_base_url"] or llm.get("base_url") or os.getenv("LLM_BASE_URL")
            or "https://api.openai.com/v1"
        ).strip(),
        "aux_api_key": (llm["aux_api_key"] or llm.get("api_key") or os.getenv("LLM_API_KEY") or "").strip(),
    }


def get_llm_fallback_config() -> dict[str, Any]:
    llm = load_config()["llm"]
    return {
        "auto_fallback": bool(llm.get("auto_fallback", True)),
        "fallback_models": list(llm.get("fallback_models") or []),
        "fallback_cooldown_sec": int(llm.get("fallback_cooldown_sec", LLM_FALLBACK_DEFAULTS["fallback_cooldown_sec"])),
    }


def get_llm_pricing() -> dict[str, Any]:
    pricing = load_config()["llm"].get("pricing")
    return _deep_merge(LLM_PRICING_DEFAULTS, pricing) if isinstance(pricing, dict) else dict(LLM_PRICING_DEFAULTS)


def get_tts_config() -> dict[str, Any]:
    tts = _normalize_tts_config(load_config().get("tts"))
    tts["voice"] = _normalize_tts_voice(tts["voice"])
    return tts


def get_smart_voice_config() -> dict[str, Any]:
    return load_config()["smart_voice"]


def get_voice_config() -> dict[str, Any]:
    return load_config()["voice"]


def get_weather_config() -> dict[str, Any]:
    return load_config()["weather"]


def get_companion_fx_config() -> dict[str, Any]:
    return load_config()["companion_fx"]


def get_dsh_pet_config() -> dict[str, Any]:
    return load_config()["dsh_pet"]


def get_screen_watch_config() -> dict[str, Any]:
    probe = load_config().get("probe")
    watch = probe.get("screen_watch") if isinstance(probe, dict) else None
    return _deep_merge(SCREEN_WATCH_DEFAULTS, watch) if isinstance(watch, dict) else dict(SCREEN_WATCH_DEFAULTS)


def _normalize_proactive_config(saved: Any) -> dict[str, Any]:
    if not isinstance(saved, dict):
        saved = {}
    config = _deep_merge(PROACTIVE_DEFAULTS, saved)
    config["triggers"] = _normalize_config_section(PROACTIVE_DEFAULTS["triggers"], saved.get("triggers"))

    frequency = str(config["frequency"]).strip().lower()
    if frequency not in _PROACTIVE_COOLDOWN_PRESETS:
        frequency = PROACTIVE_DEFAULTS["frequency"]
    config["frequency"] = frequency

    try:
        cooldown = float(saved.get("min_cooldown_sec", 0))
    except (TypeError, ValueError, OverflowError):
        cooldown = 0
    config["min_cooldown_sec"] = (
        min(7200, max(30, cooldown))
        if math.isfinite(cooldown) and cooldown > 0
        else _PROACTIVE_COOLDOWN_PRESETS[frequency]
    )

    for key, lower, upper in (
        ("dwell_sec", 5, 600),
        ("max_unanswered", 1, 10),
        ("min_silence_after_chat_sec", 0, 3600),
    ):
        try:
            value = int(config[key])
        except (TypeError, ValueError, OverflowError):
            value = PROACTIVE_DEFAULTS[key]
        config[key] = min(upper, max(lower, value))
    return config


def get_proactive_config() -> dict[str, Any]:
    return _normalize_proactive_config(load_config().get("proactive"))


def get_life_config() -> dict[str, Any]:
    cfg = load_config()
    life = cfg.get("life", {})
    if not isinstance(life, dict):
        life = {}
    enabled = bool(life.get("enabled", True))
    try:
        interval_minutes = max(10, int(life.get("interval_minutes", 60)))
    except (TypeError, ValueError):
        interval_minutes = 60
    return {
        "enabled": enabled,
        "interval_minutes": interval_minutes,
    }


def get_memory_config() -> dict[str, Any]:
    cfg = load_config()
    mem = cfg.get("memory", {})
    if not isinstance(mem, dict):
        mem = {}
    enabled = bool(mem.get("enabled", True))
    share_across_personas = bool(mem.get("share_across_personas", False))
    try:
        extract_every_messages = max(4, int(mem.get("extract_every_messages", 10)))
    except (TypeError, ValueError):
        extract_every_messages = 10
    try:
        recall_top_k = min(12, max(1, int(mem.get("recall_top_k", 5))))
    except (TypeError, ValueError):
        recall_top_k = 5
    return {
        "enabled": enabled,
        "share_across_personas": share_across_personas,
        "extract_every_messages": extract_every_messages,
        "recall_top_k": recall_top_k,
    }


def get_agent_config() -> dict[str, Any]:
    cfg = load_config()
    ag = cfg.get("agent", {})
    if not isinstance(ag, dict):
        ag = {}
    auth_mode = str(ag.get("auth_mode") or "tiered").strip().lower()
    if auth_mode not in ("tiered", "whitelist", "auto"):
        auth_mode = "tiered"

    raw_allowed = str(ag.get("allowed_dirs") or "").strip()
    allowed_list = [
        part.strip()
        for part in re.split(r"[\r\n;]+", raw_allowed)
        if part.strip()
    ]

    raw_groups = ag.get("groups", {})
    if not isinstance(raw_groups, dict):
        raw_groups = {}
    groups = {
        "system": bool(raw_groups.get("system", True)),
        "files": bool(raw_groups.get("files", True)),
        "shell": bool(raw_groups.get("shell", True)),
        "vision": bool(raw_groups.get("vision", True)),
        "gui": bool(raw_groups.get("gui", True)),
        "web": bool(raw_groups.get("web", True)),
    }

    return {
        "enabled": bool(ag.get("enabled", True)),
        "auth_mode": auth_mode,
        "vision_enabled": bool(ag.get("vision_enabled", True)),
        "allowed_dirs": raw_allowed,
        "allowed_dirs_list": allowed_list,
        "groups": groups,
    }


def upsert_persona(
    name: str,
    system_prompt: str,
    description: str = "",
    persona_id: str | None = None,
    life_profile: str = "",
    existence_mode: str = "digital_ai",
) -> dict[str, Any]:
    cfg = load_config()
    personas: list[dict[str, Any]] = cfg.setdefault("personas", [])
    clean_mode = (existence_mode or "digital_ai").strip().lower()
    if clean_mode not in ("digital_ai", "roleplay"):
        clean_mode = "digital_ai"

    if persona_id:
        for p in personas:
            if p["id"] == persona_id:
                p["name"] = name.strip() or p["name"]
                p["description"] = description.strip()
                p["system_prompt"] = system_prompt
                p["life_profile"] = life_profile.strip()
                p["existence_mode"] = clean_mode
                save_config(cfg, sync_env=False)
                return p

    new_persona = {
        "id": f"persona_{uuid.uuid4().hex[:8]}",
        "name": name.strip() or "未命名人设",
        "description": description.strip(),
        "system_prompt": system_prompt,
        "life_profile": life_profile.strip(),
        "existence_mode": clean_mode,
    }
    personas.append(new_persona)
    save_config(cfg, sync_env=False)
    return new_persona


def delete_persona(persona_id: str) -> dict[str, Any]:
    cfg = load_config()
    personas: list[dict[str, Any]] = cfg.get("personas", [])
    if len(personas) <= 1:
        raise ValueError("至少需要保留一套人设")
    new_list = [p for p in personas if p["id"] != persona_id]
    if len(new_list) == len(personas):
        raise KeyError("未找到指定人设")
    cfg["personas"] = new_list
    if cfg.get("active_persona_id") == persona_id:
        cfg["active_persona_id"] = new_list[0]["id"]
    return save_config(cfg, sync_env=False)


def activate_persona(persona_id: str) -> dict[str, Any]:
    cfg = load_config()
    if not any(p["id"] == persona_id for p in cfg.get("personas", [])):
        raise KeyError("未找到指定人设")
    cfg["active_persona_id"] = persona_id
    return save_config(cfg, sync_env=False)
