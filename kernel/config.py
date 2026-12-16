"""Environment-driven configuration for the headless Yui-Core v2 kernel."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(raw: Optional[str], default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_int(raw: Optional[str], default: int, *, minimum: int | None = None) -> int:
    try:
        value = int((raw or "").strip())
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    return value


def _parse_float(raw: Optional[str], default: float, *, minimum: float | None = None) -> float:
    try:
        value = float((raw or "").strip())
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    return value


def _parse_csv(raw: Optional[str], default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None:
        return default
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(dict.fromkeys(items))


def _resolve_path(raw: Optional[str], default_rel: str) -> Path:
    text = (raw or "").strip() or default_rel
    path = Path(text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@dataclass(frozen=True, slots=True)
class KernelConfig:
    host: str = "127.0.0.1"
    port: int = 8100
    core_token: str = ""
    db_path: Path = PROJECT_ROOT / "data" / "yui_kernel.db"
    timezone: str = "Europe/Madrid"
    default_user_id: str = "owner"
    default_persona_id: str = "persona_e6ed39b6"

    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_sec: float = 45.0
    llm_max_tokens: int = 2048
    aux_api_key: str = ""
    aux_base_url: str = ""
    aux_model: str = ""
    auto_fallback: bool = True
    fallback_models: tuple[str, ...] = ()
    fallback_cooldown_sec: int = 300

    # Background LLM circuit breaker
    bg_allowed_users: tuple[str, ...] = ("owner",)
    bg_active_window_hours: float = 24.0
    bg_llm_daily_limit: int = 40

    # Layer-1 Cloud Plugins
    plugins_dir: Path = PROJECT_ROOT / "plugins"
    enabled_plugins: tuple[str, ...] = ("weather", "web_search", "market")

    # Layer-2 Device RPC & Approvals
    device_rpc_timeout_sec: float = 30.0
    approval_ttl_minutes: int = 5

    # Optional Cloud Audio Forwarding
    audio_enabled: bool = False
    stt_provider: str = "auto"
    stt_base_url: str = ""
    stt_api_key: str = ""
    stt_model: str = "whisper-1"
    stt_language: str = "zh"
    tts_provider: str = "edge"
    tts_voice: str = "zh-CN-XiaoyiNeural"
    tts_api_key: str = ""
    tts_base_url: str = ""
    tts_model: str = ""

    # Usage pricing defaults (CNY per 1M tokens)
    pricing_currency: str = "CNY"
    pricing_input_per_1m: float = 2.0
    pricing_output_per_1m: float = 8.0
    pricing_cached_input_per_1m: float = 0.2
    pricing_usd_to_cny: float = 7.2
    monthly_budget: float = 50.0

    # WS keepalive, scheduler & memory guards
    ws_heartbeat_interval_sec: float = 25.0
    ws_idle_timeout_sec: float = 75.0
    ws_auth_timeout_sec: float = 10.0
    desktop_perception_ttl_sec: float = 480.0
    desktop_self_chat_keywords: tuple[str, ...] = (
        "yuankong.eu",
        "零源的书房",
        "零源学习空间",
        "零源学习工作台",
    )
    audio_max_upload_bytes: int = 10 * 1024 * 1024
    audio_max_tts_chars: int = 1200
    scheduler_enabled: bool = True

    # Multi-user auth, physical DB isolation & rate limiting
    auth_mode: str = "legacy_single"
    registry_db_path: Optional[Path] = None
    users_data_dir: Optional[Path] = None
    default_user_timezone: str = "Asia/Shanghai"
    default_daily_msg_quota: int = 120
    chat_rpm_limit: int = 30
    pair_exchange_rpm_limit: int = 5
    db_pool_max_open: int = 32
    db_pool_idle_sec: float = 300.0
    bootstrap_invite_code: str = ""
    trusted_proxies: tuple[str, ...] = ("127.0.0.1", "::1")

    @property
    def effective_registry_db_path(self) -> Path:
        return self.registry_db_path if self.registry_db_path is not None else self.db_path.parent / "registry.db"

    @property
    def effective_users_data_dir(self) -> Path:
        return self.users_data_dir if self.users_data_dir is not None else self.db_path.parent / "users"


def _parse_optional_path(raw: Optional[str]) -> Optional[Path]:
    text = (raw or "").strip()
    if not text:
        return None
    path = Path(text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _parse_auth_mode(raw: Optional[str]) -> str:
    val = (raw or "").strip().lower()
    return val if val in {"legacy_single", "multi_user"} else "legacy_single"


def load_config(
    env: Optional[Mapping[str, str]] = None, *, load_env_file: bool = True
) -> KernelConfig:
    """Build KernelConfig from environment variables (without touching legacy webui_config.json)."""
    if env is None:
        if load_env_file:
            load_dotenv(PROJECT_ROOT / ".env", override=False)
        source: Mapping[str, str] = os.environ
    else:
        source = env

    def get(name: str, default: str = "") -> str:
        val = source.get(name)
        return val.strip() if isinstance(val, str) else default

    llm_api_key = get("LLM_API_KEY") or get("OPENAI_API_KEY") or get("API_KEY")
    llm_base_url = get("LLM_BASE_URL") or get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    llm_model = get("LLM_MODEL") or get("OPENAI_MODEL") or "gpt-4o-mini"

    return KernelConfig(
        host=get("YUI_HOST", "127.0.0.1") or "127.0.0.1",
        port=_parse_int(source.get("YUI_PORT"), 8100, minimum=1),
        core_token=get("YUI_CORE_TOKEN", ""),
        db_path=_resolve_path(source.get("YUI_DB_PATH"), "data/yui_kernel.db"),
        timezone=get("YUI_TIMEZONE", "Europe/Madrid") or "Europe/Madrid",
        default_user_id=get("YUI_DEFAULT_USER_ID", "owner") or "owner",
        default_persona_id=get("YUI_DEFAULT_PERSONA_ID", "persona_e6ed39b6") or "persona_e6ed39b6",
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_timeout_sec=_parse_float(source.get("LLM_TIMEOUT_SEC"), 45.0, minimum=5.0),
        llm_max_tokens=_parse_int(source.get("LLM_MAX_TOKENS"), 2048, minimum=16),
        aux_api_key=get("LLM_AUX_API_KEY") or llm_api_key,
        aux_base_url=get("LLM_AUX_BASE_URL") or llm_base_url,
        aux_model=get("LLM_AUX_MODEL"),
        auto_fallback=_parse_bool(source.get("LLM_AUTO_FALLBACK"), True),
        fallback_models=_parse_csv(source.get("LLM_FALLBACK_MODELS"), ()),
        fallback_cooldown_sec=_parse_int(source.get("LLM_FALLBACK_COOLDOWN_SEC"), 300, minimum=0),
        bg_allowed_users=_parse_csv(source.get("YUI_BG_ALLOWED_USERS"), ("owner",)),
        bg_active_window_hours=_parse_float(source.get("YUI_BG_ACTIVE_WINDOW_HOURS"), 24.0, minimum=0.0),
        bg_llm_daily_limit=_parse_int(source.get("YUI_BG_LLM_DAILY_LIMIT"), 40, minimum=0),
        plugins_dir=_resolve_path(source.get("YUI_PLUGINS_DIR"), "plugins"),
        enabled_plugins=_parse_csv(source.get("YUI_ENABLED_PLUGINS"), ("weather", "web_search", "market")),
        device_rpc_timeout_sec=_parse_float(source.get("YUI_DEVICE_RPC_TIMEOUT_SEC"), 30.0, minimum=1.0),
        approval_ttl_minutes=_parse_int(source.get("YUI_APPROVAL_TTL_MINUTES"), 5, minimum=1),
        audio_enabled=_parse_bool(source.get("YUI_AUDIO_ENABLED"), False),
        stt_provider=get("STT_PROVIDER", "auto") or "auto",
        stt_base_url=get("STT_BASE_URL"),
        stt_api_key=get("STT_API_KEY"),
        stt_model=get("STT_MODEL", "whisper-1") or "whisper-1",
        stt_language=get("STT_LANGUAGE", "zh") or "zh",
        tts_provider=get("TTS_PROVIDER", "edge") or "edge",
        tts_voice=get("TTS_VOICE", "zh-CN-XiaoyiNeural") or "zh-CN-XiaoyiNeural",
        tts_api_key=get("TTS_API_KEY"),
        tts_base_url=get("TTS_BASE_URL"),
        tts_model=get("TTS_MODEL"),
        pricing_currency=get("YUI_PRICING_CURRENCY", "CNY") or "CNY",
        pricing_input_per_1m=_parse_float(source.get("YUI_PRICE_INPUT_PER_1M"), 2.0, minimum=0.0),
        pricing_output_per_1m=_parse_float(source.get("YUI_PRICE_OUTPUT_PER_1M"), 8.0, minimum=0.0),
        pricing_cached_input_per_1m=_parse_float(source.get("YUI_PRICE_CACHED_PER_1M"), 0.2, minimum=0.0),
        pricing_usd_to_cny=_parse_float(source.get("YUI_USD_TO_CNY"), 7.2, minimum=0.1),
        monthly_budget=_parse_float(source.get("YUI_MONTHLY_BUDGET"), 50.0, minimum=0.0),
        ws_heartbeat_interval_sec=_parse_float(
            source.get("YUI_WS_HEARTBEAT_SEC"), 25.0, minimum=1.0
        ),
        ws_idle_timeout_sec=_parse_float(
            source.get("YUI_WS_IDLE_TIMEOUT_SEC"), 75.0, minimum=5.0
        ),
        ws_auth_timeout_sec=_parse_float(
            source.get("YUI_WS_AUTH_TIMEOUT_SEC"), 10.0, minimum=1.0
        ),
        desktop_perception_ttl_sec=_parse_float(
            source.get("YUI_DESKTOP_PERCEPTION_TTL_SEC"), 480.0, minimum=30.0
        ),
        desktop_self_chat_keywords=_parse_csv(
            source.get("YUI_DESKTOP_SELF_CHAT_KEYWORDS"),
            ("yuankong.eu", "零源的书房", "零源学习空间", "零源学习工作台"),
        ),
        audio_max_upload_bytes=_parse_int(
            source.get("YUI_AUDIO_MAX_UPLOAD_MB"), 10, minimum=1
        )
        * 1024
        * 1024,
        audio_max_tts_chars=_parse_int(
            source.get("YUI_AUDIO_MAX_TTS_CHARS"), 1200, minimum=50
        ),
        scheduler_enabled=_parse_bool(source.get("YUI_SCHEDULER_ENABLED"), True),
        auth_mode=_parse_auth_mode(get("AUTH_MODE") or get("YUI_AUTH_MODE")),
        registry_db_path=_parse_optional_path(source.get("YUI_REGISTRY_DB_PATH")),
        users_data_dir=_parse_optional_path(source.get("YUI_USERS_DATA_DIR")),
        default_user_timezone=get("YUI_DEFAULT_USER_TIMEZONE", "Asia/Shanghai") or "Asia/Shanghai",
        default_daily_msg_quota=_parse_int(source.get("YUI_DEFAULT_DAILY_MSG_QUOTA"), 120, minimum=0),
        chat_rpm_limit=_parse_int(source.get("YUI_CHAT_RPM_LIMIT"), 30, minimum=0),
        pair_exchange_rpm_limit=_parse_int(source.get("YUI_PAIR_EXCHANGE_RPM_LIMIT"), 5, minimum=1),
        db_pool_max_open=_parse_int(source.get("YUI_DB_POOL_MAX_OPEN"), 32, minimum=2),
        db_pool_idle_sec=_parse_float(source.get("YUI_DB_POOL_IDLE_SEC"), 300.0, minimum=1.0),
        bootstrap_invite_code=get("YUI_BOOTSTRAP_INVITE_CODE", ""),
        trusted_proxies=_parse_csv(source.get("YUI_TRUSTED_PROXIES"), ("127.0.0.1", "::1")),
    )
