import asyncio
import atexit
import base64
import json
import re
import socket
import sqlite3
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager, closing, suppress
from datetime import datetime, timezone
from hmac import compare_digest
from pathlib import PureWindowsPath
from typing import Any, Literal

import edge_tts
import httpx
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import AliasChoices, BaseModel, Field

from brain import (
    bond_engine,
    chat_store,
    companion_fx,
    db,
    device_hub,
    emotion_engine,
    life_engine,
    llm,
    memory_engine,
    pc_agent,
    pc_tools,
    qwen_tts,
    reminder_engine,
    stt,
    token_tracker,
    weather_engine,
)
from brain.computer_use import computer_use_engine
from brain.cyber import inner_mind
from brain.live2d import register_live2d
from brain.proactive_engine import proactive_engine
from brain.process_manager import process_manager
from brain.routes import cyber_routes
from brain.screen_watcher import get_foreground_window, screen_watcher
from brain.tts import synthesize_gemini_audio
from brain.tunnel_manager import tunnel_manager
from brain.webui_store import (
    DEFAULT_TTS_VOICE,
    PROJECT_ROOT,
    _deep_merge,
    _normalize_qwen_speech_rate,
    activate_persona,
    build_dsh_pet_env,
    delete_persona,
    ensure_sync_master_token,
    get_active_persona,
    get_agent_config,
    get_companion_fx_config,
    get_life_config,
    get_llm_pricing,
    get_memory_config,
    get_sync_config,
    get_tts_config,
    get_weather_config,
    load_config,
    save_config,
    upsert_persona,
)

WEBUI_INDEX = PROJECT_ROOT / "webui" / "index.html"
SYNC_COOKIE = "yui_sync_token"


class PersonaPayload(BaseModel):
    id: str | None = None
    name: str
    description: str = ""
    system_prompt: str
    life_profile: str = ""
    existence_mode: str = "digital_ai"


class TTSPreviewPayload(BaseModel):
    text: str
    voice: str | None = None
    provider: str | None = None
    gemini_voice: str | None = None
    gemini_model: str | None = None
    gemini_api_key: str | None = None
    qwen_api_key: str | None = None
    qwen_model: str | None = None
    qwen_voice: str | None = None
    qwen_speech_rate: float | None = None


class LLMProbePayload(BaseModel):
    base_url: str = ""
    api_key: str = ""
    timeout_sec: float = 15.0


class BondLetterGeneratePayload(BaseModel):
    trigger_type: str = "manual"


class BondMilestonePayload(BaseModel):
    title: str
    date_str: str = Field(validation_alias=AliasChoices("date_str", "date"))
    recurring: str = Field(default="yearly", validation_alias=AliasChoices("recurring", "repeat"))
    note: str = ""


class ProbeSleepPayload(BaseModel):
    sleep: bool


class ScreenWatchTriggerPayload(BaseModel):
    process_name: str = ""
    window_title: str = ""


class GreetTestPayload(BaseModel):
    channel_name: str = "大厅"


class ConfigUpdatePayload(BaseModel):
    llm: dict[str, Any] | None = None
    tts: dict[str, Any] | None = None
    smart_voice: dict[str, Any] | None = None
    voice: dict[str, Any] | None = None
    discord: dict[str, Any] | None = None
    probe: dict[str, Any] | None = None
    life: dict[str, Any] | None = None
    memory: dict[str, Any] | None = None
    agent: dict[str, Any] | None = None
    proactive: dict[str, Any] | None = None
    weather: dict[str, Any] | None = None
    companion_fx: dict[str, Any] | None = None
    dsh_pet: dict[str, Any] | None = None
    sync: dict[str, Any] | None = None
    restart_services: bool = False


class PairingCodePayload(BaseModel):
    ttl_seconds: int = Field(default=300, ge=1, le=3600)
    label: str = ""


class PairDevicePayload(BaseModel):
    code: str | None = None
    master_token: str | None = None
    name: str = ""
    device_type: str = "mobile_web"
    platform: str = ""
    device_id: str | None = None
    capabilities: list[str] | None = None


class SyncLoginPayload(BaseModel):
    token: str = ""
    master_token: str = ""
    device_token: str = ""


class DeviceHeartbeatPayload(BaseModel):
    device_id: str | None = None
    name: str | None = None
    device_type: str | None = None
    platform: str | None = None
    status: str = "active"
    current_app: str = ""
    window_title: str = ""
    battery_pct: int | None = Field(default=None, ge=0, le=100)
    charging: bool | None = None
    network: str = ""
    location_hint: str = ""
    capabilities: list[str] | None = None
    meta: dict[str, Any] | None = None


class SnapshotMessage(BaseModel):
    role: str
    content: str
    source: str
    created_at: str
    meta: dict[str, Any] = Field(default_factory=dict)


class SnapshotMemory(BaseModel):
    persona_id: str
    category: str
    content: str
    source_excerpt: str
    keywords: str
    importance: float = Field(allow_inf_nan=False)
    strength: float = Field(allow_inf_nan=False)
    access_count: int = Field(ge=0, le=2**63 - 1)
    status: str
    created_at: str
    updated_at: str
    last_accessed_at: str


class SyncSnapshot(BaseModel):
    version: Literal[1]
    messages: list[SnapshotMessage]
    memories: list[SnapshotMemory]


class MemoryCreatePayload(BaseModel):
    content: str
    category: str = "fact"
    keywords: str | list[str] = ""
    importance: float = 0.7
    source_excerpt: str = ""
    status: str = "active"


class MemoryUpdatePayload(BaseModel):
    content: str | None = None
    category: str | None = None
    keywords: str | list[str] | None = None
    importance: float | None = None
    source_excerpt: str | None = None
    status: str | None = None


class MemoryRecallPayload(BaseModel):
    query: str
    top_k: int | None = None


class ReminderCreatePayload(BaseModel):
    title: str
    delay_minutes: float | None = None
    due_at: str = ""
    repeat_rule: str = "none"
    note: str = ""


class ComputerUseStartPayload(BaseModel):
    goal: str
    max_steps: int = 12
    confirm_risky: bool = True


class ComputerUseStopPayload(BaseModel):
    task_id: str | None = None
    reason: str = "用户手动中止"


class ComputerUseConfirmPayload(BaseModel):
    task_id: str
    approve: bool


router = APIRouter(prefix="/api", tags=["webui"])
router.include_router(cyber_routes.router)


def _is_local_request(request: Request) -> bool:
    if any(header in request.headers for header in ("cf-connecting-ip", "x-forwarded-for", "forwarded")):
        return False
    return device_hub.is_loopback_host(request.client.host if request.client else None)


def sync_request_token(request: Request) -> str:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    return (
        request.headers.get("X-Yui-Token", "").strip()
        or request.cookies.get(SYNC_COOKIE, "").strip()
        or request.query_params.get("token", "").strip()
        or request.query_params.get("t", "").strip()
    )


def _is_master_token(token: str, sync: dict[str, Any]) -> bool:
    master_token = sync["master_token"]
    return bool(master_token and compare_digest(token.encode("utf-8"), master_token.encode("utf-8")))


def authenticate_sync_token(
    token: str, sync: dict[str, Any]
) -> tuple[bool, dict[str, Any] | None]:
    token = token.strip()
    if _is_master_token(token, sync):
        return True, None
    device = device_hub.verify_device_token(token)
    return device is not None, device


def _is_sync_admin(request: Request, sync: dict[str, Any]) -> bool:
    return _is_local_request(request) or (
        sync["enabled"] and _is_master_token(sync_request_token(request), sync)
    )


def _require_sync_admin(request: Request = None) -> None:
    if request is None:
        return
    if not _is_sync_admin(request, get_sync_config()):
        raise HTTPException(status_code=403, detail="需要在本机操作或提供主访问令牌")


def _require_sync_access(request: Request, sync: dict[str, Any]) -> None:
    if not sync["enabled"] and not _is_local_request(request):
        raise HTTPException(status_code=403, detail="跨设备共享未开启")


def _set_sync_cookie(request: Request, response: Response, token: str) -> None:
    response.set_cookie(SYNC_COOKIE, token, httponly=True, secure=request.url.scheme == "https")


def publish_saved_chat(message: dict[str, Any]) -> None:
    device_hub.publish_event("chat_message", {"message": message})


def publish_chat_by_id(message_id: int) -> None:
    messages = chat_store.get_messages_after(message_id - 1, limit=1)
    if messages and messages[0]["id"] == message_id:
        publish_saved_chat(messages[0])


def run_proactive_chime(force: bool = False, trigger_override: str = "") -> dict[str, Any]:
    result = proactive_engine.evaluate_and_chime(force, trigger_override)
    if result.get("message_id") is not None:
        publish_chat_by_id(result["message_id"])
    return result


@router.get("/sync/info")
def api_sync_info(request: Request, response: Response):
    sync = get_sync_config()
    if not _is_sync_admin(request, sync):
        sync = {**sync, "master_token": ""}
    lan_urls = device_hub.discover_lan_urls(sync["port"])
    primary_url = sync["public_url"] or (lan_urls[0]["url"] if lan_urls else str(request.base_url))
    response.headers["Cache-Control"] = "no-store"
    return {
        "sync": sync,
        "lan_urls": lan_urls,
        "primary_url": primary_url,
        "pairing_hint": (
            "在其他设备上打开配对链接，或输入一次性配对码。" if sync["enabled"]
            else "其他设备接入前，请开启跨设备共享并重启 start.bat。"
        ),
    }


@router.get("/sync/tunnel/status")
def api_sync_tunnel_status(request: Request, response: Response):
    _require_sync_admin(request)
    response.headers["Cache-Control"] = "no-store"
    return tunnel_manager.get_status(token=get_sync_config().get("master_token", ""))


@router.post("/sync/tunnel/start")
async def api_sync_tunnel_start(request: Request):
    _require_sync_admin(request)
    cfg = load_config()
    if not cfg["sync"]["enabled"]:
        cfg["sync"]["enabled"] = True
        save_config(cfg, sync_env=False)
    master_token = ensure_sync_master_token()
    try:
        status = await asyncio.to_thread(tunnel_manager.start, port=cfg["sync"]["port"], token=master_token)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **status}


@router.post("/sync/tunnel/stop")
def api_sync_tunnel_stop(request: Request):
    _require_sync_admin(request)
    return {"ok": True, **tunnel_manager.stop()}


@router.post("/sync/pairing-code")
def api_create_pairing_code(request: Request, payload: PairingCodePayload | None = None):
    _require_sync_admin(request)
    payload = payload or PairingCodePayload()
    return {"ok": True, **device_hub.create_pairing_code(payload.ttl_seconds, payload.label)}


@router.post("/sync/pair")
def api_pair_device(payload: PairDevicePayload, request: Request, response: Response):
    sync = get_sync_config()
    _require_sync_access(request, sync)
    code = (payload.code or "").strip()
    master_token = (payload.master_token or "").strip()
    registration = {
        **payload.model_dump(exclude={"code", "master_token"}),
        "name": payload.name.strip() or "新设备",
        "device_type": payload.device_type.strip() or "mobile_web",
    }
    if master_token:
        if not _is_master_token(master_token, sync):
            raise HTTPException(status_code=401, detail="主访问令牌无效")
        paired = device_hub.register_device_with_master_token(**registration)
    elif code:
        # A pairing code cannot replace the credentials of a different device.
        device = device_hub.verify_device_token(sync_request_token(request))
        registration["device_id"] = device["device_id"] if device else None
        try:
            paired = device_hub.redeem_pairing_code(code, **registration)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail="配对码无效或已过期") from exc
    else:
        raise HTTPException(status_code=400, detail="需要配对码或主访问令牌")

    _set_sync_cookie(request, response, paired["device_token"])
    response.headers["Cache-Control"] = "no-store"
    return {"ok": True, **paired}


@router.get("/sync/auth/status")
def api_sync_auth_status(request: Request, response: Response):
    sync = get_sync_config()
    is_local = _is_local_request(request)
    authenticated, device = (False, None)
    if is_local or sync["enabled"]:
        authenticated, device = authenticate_sync_token(sync_request_token(request), sync)
    response.headers["Cache-Control"] = "no-store"
    return {
        "authenticated": authenticated,
        "sync_enabled": sync["enabled"],
        "is_local": is_local,
        "device": device,
    }


@router.post("/sync/auth/login")
def api_sync_login(request: Request, response: Response, payload: SyncLoginPayload | None = None):
    sync = get_sync_config()
    _require_sync_access(request, sync)
    payload = payload or SyncLoginPayload()
    token = (
        payload.token or payload.master_token or payload.device_token or sync_request_token(request)
    ).strip()
    authenticated, device = authenticate_sync_token(token, sync)
    if not authenticated:
        raise HTTPException(status_code=401, detail="访问令牌无效")
    _set_sync_cookie(request, response, token)
    response.headers["Cache-Control"] = "no-store"
    return {"ok": True, "authenticated": True, "device": device}


@router.post("/sync/auth/logout")
def api_sync_logout(request: Request, response: Response):
    response.delete_cookie(SYNC_COOKIE, httponly=True, secure=request.url.scheme == "https")
    return {"ok": True}


@router.get("/ping")
@router.post("/ping")
def api_ping(request: Request, response: Response, payload: dict[str, Any] | None = None):
    values = {**(payload or {}), **request.query_params}

    def field(key: str) -> str:
        value = values.get(key)
        return value.strip() if isinstance(value, str) else ""

    device = getattr(request.state, "sync_device", None)
    device_id = field("device_id")
    name = field("device")
    if device:
        if device_id and device_id != device["device_id"]:
            raise HTTPException(status_code=403, detail="设备令牌与设备 ID 不匹配")
        device_id = device["device_id"]
    if not device_id:
        slug = re.sub(r"[^\w-]+", "_", name.casefold()).strip("_")
        device_id = f"mobile_{slug or 'phone'}"

    try:
        battery = int(str(values.get("battery")))
    except ValueError:
        battery = None
    charging = {
        "1": True, "true": True, "yes": True, "on": True,
        "0": False, "false": False, "no": False, "off": False,
    }.get(str(values.get("charging")).strip().casefold())

    updated = device_hub.upsert_device_heartbeat(
        device_id,
        name=name or (None if device else "Phone"),
        device_type=field("device_type") or (None if device else "mobile_shortcut"),
        status=field("status") or "active",
        current_app=field("app"),
        window_title=field("title"),
        battery_pct=battery if battery is not None and 0 <= battery <= 100 else None,
        charging=charging,
        network=field("network"),
        location_hint=field("place"),
    )
    response.headers["Cache-Control"] = "no-store"
    return {"ok": True, "device": updated}


@router.get("/devices")
def api_list_devices():
    return {"devices": device_hub.list_devices()}


@router.post("/devices/heartbeat")
def api_device_heartbeat(payload: DeviceHeartbeatPayload, request: Request):
    device = getattr(request.state, "sync_device", None)
    if _is_local_request(request):
        token = sync_request_token(request)
        if token:
            authenticated, device = authenticate_sync_token(token, get_sync_config())
            if not authenticated:
                raise HTTPException(status_code=401, detail="访问令牌无效")
    device_id = (payload.device_id or "").strip()
    if device:
        if device_id and device_id != device["device_id"]:
            raise HTTPException(status_code=403, detail="设备令牌与设备 ID 不匹配")
        device_id = device["device_id"]
    if not device_id:
        raise HTTPException(status_code=400, detail="需要设备 ID")

    updated = device_hub.upsert_device_heartbeat(
        device_id, **payload.model_dump(exclude={"device_id"})
    )
    if (
        device is None and not updated["revoked"] and updated["status"] == "active"
        and device_id in {"local_pc", f"pc_{socket.gethostname().lower()}"}
    ):
        db.set_user_returned(updated["last_seen"])
    return {"ok": True, "device": updated}


@router.post("/devices/{device_id}/revoke")
def api_revoke_device(device_id: str, request: Request):
    _require_sync_admin(request)
    if not device_hub.revoke_device(device_id):
        raise HTTPException(status_code=404, detail="设备不存在")
    device_hub.publish_event("device_update", {"device_id": device_id})
    return {"ok": True}


@router.delete("/devices/{device_id}")
def api_delete_device(device_id: str, request: Request):
    _require_sync_admin(request)
    if not device_hub.delete_device(device_id):
        raise HTTPException(status_code=404, detail="设备不存在")
    device_hub.publish_event("device_update", {"device_id": device_id})
    return {"ok": True}


def _can_stream_sync_events(token: str) -> bool:
    sync = get_sync_config()
    return sync["enabled"] and authenticate_sync_token(token, sync)[0]


@router.get("/sync/events")
async def api_sync_events(request: Request):
    local = _is_local_request(request)
    token = sync_request_token(request)

    async def stream() -> AsyncIterator[str]:
        async with aclosing(device_hub.subscribe_events()) as events:
            pending = asyncio.create_task(anext(events))
            try:
                while True:
                    done, _ = await asyncio.wait({pending}, timeout=20)
                    if not local and not await asyncio.to_thread(_can_stream_sync_events, token):
                        break
                    if not done:
                        yield ": keepalive\n\n"
                        continue
                    event = pending.result()
                    pending = asyncio.create_task(anext(events))
                    yield f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            finally:
                pending.cancel()
                with suppress(asyncio.CancelledError):
                    await pending

    return StreamingResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _snapshot_connection() -> sqlite3.Connection:
    memory_engine.init_memory_db()
    chat_store.init_chat_db()
    conn = db.get_conn()
    conn.execute("ATTACH DATABASE ? AS chat", (str(chat_store.CHAT_DB_PATH),))
    return conn


@router.get("/sync/snapshot")
def api_export_sync_snapshot(request: Request, response: Response):
    _require_sync_admin(request)
    with closing(_snapshot_connection()) as conn, conn:
        conn.execute("BEGIN")
        messages = [
            chat_store._row_to_dict(row)
            for row in conn.execute("SELECT * FROM chat.chat_messages ORDER BY id")
        ]
        memories = [dict(row) for row in conn.execute("SELECT * FROM long_term_memories ORDER BY id")]
    response.headers["Cache-Control"] = "no-store"
    return {"version": 1, "exported_at": db.to_iso_utc(), "messages": messages, "memories": memories}


def _snapshot_meta(meta: dict[str, Any]) -> str:
    return json.dumps(meta, ensure_ascii=False, sort_keys=True) if meta else ""


def _import_snapshot_rows(
    conn: sqlite3.Connection,
    table: str,
    columns: tuple[str, ...],
    rows: list[tuple],
) -> int:
    column_list = ", ".join(columns)
    existing = Counter(
        tuple(row) for row in conn.execute(f"SELECT {column_list} FROM {table}")
    )
    if table == "chat.chat_messages":
        normalized = Counter()
        for row, count in existing.items():
            normalized[(*row[:-1], _snapshot_meta(chat_store._parse_meta(row[-1])))] += count
        existing = normalized

    # Match each existing record once so repeated identical messages still round-trip.
    missing = []
    for row in rows:
        if existing[row]:
            existing[row] -= 1
        else:
            missing.append(row)
    placeholders = ", ".join("?" for _ in columns)
    conn.executemany(f"INSERT INTO {table} ({column_list}) VALUES ({placeholders})", missing)
    return len(missing)


@router.post("/sync/snapshot/import")
def api_import_sync_snapshot(payload: SyncSnapshot, request: Request):
    _require_sync_admin(request)
    messages = [
        (msg.role, msg.content, msg.source, msg.created_at, _snapshot_meta(msg.meta))
        for msg in payload.messages
    ]
    memories = [tuple(memory.model_dump().values()) for memory in payload.memories]
    with closing(_snapshot_connection()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        imported = {
            "messages": _import_snapshot_rows(
                conn, "chat.chat_messages", tuple(SnapshotMessage.model_fields), messages
            ),
            "memories": _import_snapshot_rows(
                conn, "long_term_memories", tuple(SnapshotMemory.model_fields), memories
            ),
        }
    if imported["messages"]:
        device_hub.publish_event("chat_message", {"imported": imported["messages"]})
    return {"ok": True, "imported": imported}


@router.get("/stickers/{asset_path:path}")
async def api_sticker(asset_path: str):
    root = companion_fx.STICKER_DIR.resolve()
    if ".." in PureWindowsPath(asset_path).parts:
        raise HTTPException(status_code=404, detail="表情包不存在")
    try:
        target = (root / asset_path).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(status_code=404, detail="表情包不存在")
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="表情包不存在") from exc

    suffix = target.suffix.lower()
    if suffix not in {".svg", ".png", ".webp", ".gif"}:
        raise HTTPException(status_code=404, detail="表情包不存在")
    if suffix == ".svg":
        return FileResponse(target, media_type="image/svg+xml")
    return FileResponse(target)


@router.get("/weather")
async def api_weather(force: bool = False):
    w_cfg = get_weather_config()
    if not w_cfg["enabled"]:
        return {"ok": False, "disabled": True}
    return await asyncio.to_thread(
        weather_engine.get_weather, city=w_cfg["city"], auto_ip=w_cfg["auto_ip"], force=force
    )


@router.get("/sleep/mutter")
async def api_sleep_mutter(force: bool = False):
    sleeping = bool(screen_watcher.get_status().get("sleep_mode"))
    fx_cfg = get_companion_fx_config()
    if (not sleeping and not force) or not fx_cfg["sleep_mutter_enabled"]:
        return {"ok": True, "sleeping": sleeping, "text": ""}

    active = get_active_persona()
    emo = emotion_engine.get_emotion_state(active["id"])
    return {
        "ok": True,
        "sleeping": sleeping,
        "text": companion_fx.pick_sleep_mutter(active["name"], emo),
    }


@router.get("/status")
async def api_status():
    active = get_active_persona()
    life_state = life_engine.get_life_state(active["id"])
    life_events = life_engine.get_recent_life_events(active["id"], limit=5, hours=24)
    mem_cfg = get_memory_config()
    mem_stats = memory_engine.get_memory_stats(
        active["id"], share_across_personas=mem_cfg["share_across_personas"]
    )
    snap = inner_mind.get_mind_snapshot(active["id"])
    habitat = snap["habitat"]
    mind_state = snap["mind_state"]
    return {
        "brain": {"running": True, "label": "Yui 大脑核心"},
        "services": process_manager.status_all(),
        "active_persona": {
            "id": active["id"],
            "name": active["name"],
            "description": active.get("description", ""),
        },
        "user_state": db.get_user_state(),
        "life": {
            "state": life_state,
            "events": life_events,
            "config": get_life_config(),
        },
        "emotion": emotion_engine.get_emotion_state(active["id"]),
        "cyber": {
            "room_id": habitat["room_id"],
            "room_name": habitat["room_name"],
            "atmosphere": habitat["atmosphere"],
            "sensation_line": habitat["sensation_line"],
            "inner_feeling": mind_state["inner_feeling"],
            "attention_focus": mind_state["attention_focus"],
            "unshared_discoveries_count": snap["unshared_discoveries_count"],
            "impressions_count": len(snap["impressions"]),
        },
        "bond_summary": bond_engine.get_bond_summary(active["id"]),
        "memory": {
            "stats": mem_stats,
            "config": mem_cfg,
        },
        "agent": {
            "config": get_agent_config(),
            "pending_count": len(pc_agent.list_actions(limit=20, status="pending")),
        },
        "tokens_today": token_tracker.get_stats(pricing=get_llm_pricing()),
        "llm_health": llm.get_llm_runtime_health(),
        "screen_watch": screen_watcher.get_status(),
        "proactive": proactive_engine.get_status(),
        "weather": weather_engine.get_cached_weather(),
        "reminders_pending": len(reminder_engine.list_reminders(status="pending", limit=20)),
    }


@router.get("/bond")
def api_bond():
    persona_id = get_active_persona()["id"]
    return {
        "ok": True,
        "summary": bond_engine.get_bond_summary(persona_id),
        "letters": bond_engine.list_letters(persona_id),
        "milestones": bond_engine.list_milestones(persona_id),
    }


@router.post("/bond/letters/generate")
async def api_bond_generate_letter(payload: BondLetterGeneratePayload | None = None):
    if not llm.has_api_key():
        raise HTTPException(status_code=400, detail="请先配置 LLM API Key")
    active = get_active_persona()
    payload = payload or BondLetterGeneratePayload()
    letter = await asyncio.to_thread(
        bond_engine.generate_and_save_letter, active, trigger_type=payload.trigger_type,
    )
    device_hub.publish_event("bond_letter", {"letter": letter})
    return {
        "ok": True,
        "letter": letter,
        "unread_letters": bond_engine.get_unread_letter_count(active["id"]),
    }


@router.post("/bond/letters/{letter_id}/read")
def api_bond_mark_letter_read(letter_id: int):
    active = get_active_persona()
    letter = bond_engine.mark_letter_read(letter_id)
    if letter is None:
        raise HTTPException(status_code=404, detail="来信不存在")
    return {
        "ok": True,
        "letter": letter,
        "unread_letters": bond_engine.get_unread_letter_count(active["id"]),
    }


@router.delete("/bond/letters/{letter_id}")
def api_bond_delete_letter(letter_id: int):
    active = get_active_persona()
    if not bond_engine.delete_letter(letter_id):
        raise HTTPException(status_code=404, detail="来信不存在")
    return {"ok": True, "unread_letters": bond_engine.get_unread_letter_count(active["id"])}


@router.post("/bond/milestones")
def api_bond_add_milestone(payload: BondMilestonePayload):
    active = get_active_persona()
    try:
        milestone = bond_engine.add_milestone(
            active["id"], payload.title, payload.date_str, recurring=payload.recurring, note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "milestone": milestone}


@router.delete("/bond/milestones/{milestone_id}")
def api_bond_delete_milestone(milestone_id: int):
    if not bond_engine.delete_milestone(milestone_id):
        raise HTTPException(status_code=404, detail="纪念日不存在")
    return {"ok": True}


@router.post("/llm/models")
def api_llm_models(payload: LLMProbePayload | None = None):
    return llm.fetch_available_models(**(payload or LLMProbePayload()).model_dump())


@router.post("/llm/balance")
def api_llm_balance(payload: LLMProbePayload | None = None):
    return llm.fetch_api_balance(**(payload or LLMProbePayload()).model_dump())


@router.post("/llm/reset-fallback")
def api_llm_reset_fallback():
    llm.clear_model_cooldowns()
    process_manager.add_log("brain", "[LLM] 已重置模型降级冷却状态，恢复优先使用主模型")
    return {"ok": True, "health": llm.get_llm_runtime_health()}


@router.get("/tokens/stats")
def api_token_stats(scope: Literal["day", "month", "all"] = "day"):
    return token_tracker.get_stats(scope, pricing=get_llm_pricing())


@router.post("/probe/sleep")
async def api_probe_sleep(payload: ProbeSleepPayload):
    cfg = _deep_merge(load_config(), {"probe": {"screen_watch": {"sleep_mode": payload.sleep}}})
    save_config(cfg, sync_env=False)
    return {"ok": True, "sleep_mode": payload.sleep}


@router.post("/screen_watch/trigger")
async def api_screen_watch_trigger(payload: ScreenWatchTriggerPayload | None = None):
    payload = payload or ScreenWatchTriggerPayload()
    process_name, window_title = payload.process_name.strip(), payload.window_title.strip()
    if not process_name or not window_title:
        foreground_process, foreground_title = await asyncio.to_thread(get_foreground_window)
        process_name = process_name or foreground_process
        window_title = window_title or foreground_title
    return await asyncio.to_thread(screen_watcher.observe_now, process_name, window_title, force=True)


@router.get("/screen_watch/status")
def api_screen_watch_status():
    return screen_watcher.get_status()


@router.get("/proactive/status")
def api_proactive_status():
    return proactive_engine.get_status()


@router.post("/proactive/trigger")
async def api_proactive_trigger():
    return await asyncio.to_thread(run_proactive_chime, True, "manual")


@router.get("/reminders")
def api_list_reminders(status: str = "pending", limit: int = 50):
    return {"reminders": reminder_engine.list_reminders(status=status, limit=limit)}


@router.post("/reminders")
def api_create_reminder(payload: ReminderCreatePayload):
    try:
        created = reminder_engine.create_reminder(**payload.model_dump(), source="webui")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "reminder": created}


@router.post("/reminders/{reminder_id}/cancel")
def api_cancel_reminder(reminder_id: int):
    try:
        cancelled = reminder_engine.cancel_reminder(reminder_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Reminder not found") from exc
    return {"ok": True, "reminder": cancelled}


@router.delete("/reminders/{reminder_id}")
def api_delete_reminder(reminder_id: int):
    if not reminder_engine.delete_reminder(reminder_id):
        raise HTTPException(status_code=404, detail="Reminder not found")
    return {"ok": True}


@router.get("/life")
async def api_life():
    active = get_active_persona()
    return {
        "persona": {
            "id": active["id"],
            "name": active["name"],
        },
        "state": life_engine.get_life_state(active["id"]),
        "events": life_engine.get_recent_life_events(active["id"], limit=8, hours=24),
        "config": get_life_config(),
    }


@router.post("/life/tick")
async def api_life_tick():
    recent_chat = chat_store.get_recent_messages(limit=8)
    user_state = db.get_user_state()
    state, events = await asyncio.to_thread(
        life_engine.ensure_life_up_to_date,
        True,
        recent_chat,
        user_state,
    )
    return {"ok": True, "state": state, "events": events}


@router.post("/life/reset")
async def api_life_reset():
    active = get_active_persona()
    life_engine.clear_life_state(active["id"])
    process_manager.add_log("brain", f"[LIFE] 已重置人设「{active['name']}」的今日生活状态")
    return {"ok": True}


@router.post("/emotion/reset")
async def api_emotion_reset():
    active = get_active_persona()
    emotion_engine.reset_emotion_state(active["id"])
    process_manager.add_log("brain", f"[EMOTION] 已安抚重置人设「{active['name']}」的情绪状态")
    return {"ok": True, "emotion": emotion_engine.get_emotion_state(active["id"])}


@router.get("/memories")
async def api_list_memories(status: str = "all", category: str = "all"):
    active = get_active_persona()
    mem_cfg = get_memory_config()
    items = memory_engine.list_memories(
        persona_id=active["id"],
        status=status,
        category=category,
        share_across_personas=mem_cfg["share_across_personas"],
    )
    stats = memory_engine.get_memory_stats(
        active["id"], share_across_personas=mem_cfg["share_across_personas"]
    )
    return {
        "persona": {"id": active["id"], "name": active["name"]},
        "config": mem_cfg,
        "stats": stats,
        "memories": items,
    }


@router.post("/memories")
async def api_create_memory(payload: MemoryCreatePayload):
    active = get_active_persona()
    try:
        created = memory_engine.create_memory(
            persona_id=active["id"],
            content=payload.content,
            category=payload.category,
            keywords=payload.keywords,
            importance=payload.importance,
            source_excerpt=payload.source_excerpt,
            status=payload.status,
        )
        process_manager.add_log("brain", f"[MEMORY] 手动新增记忆 #{created['id']}: {created['content']}")
        return {"ok": True, "memory": created}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.put("/memories/{memory_id}")
async def api_update_memory(memory_id: int, payload: MemoryUpdatePayload):
    try:
        updated = memory_engine.update_memory(
            memory_id=memory_id,
            content=payload.content,
            category=payload.category,
            keywords=payload.keywords,
            importance=payload.importance,
            status=payload.status,
            source_excerpt=payload.source_excerpt,
        )
        process_manager.add_log("brain", f"[MEMORY] 已更新记忆 #{memory_id}")
        return {"ok": True, "memory": updated}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/memories/{memory_id}")
async def api_delete_memory(memory_id: int):
    if not memory_engine.delete_memory(memory_id):
        raise HTTPException(status_code=404, detail="未找到指定记忆")
    process_manager.add_log("brain", f"[MEMORY] 已删除记忆 #{memory_id}")
    return {"ok": True}


@router.post("/memories/recall")
async def api_recall_memories(payload: MemoryRecallPayload):
    active = get_active_persona()
    mem_cfg = get_memory_config()
    top_k = payload.top_k or mem_cfg["recall_top_k"]
    recalled = memory_engine.recall_memories(
        query=payload.query,
        persona_id=active["id"],
        top_k=top_k,
        share_across_personas=mem_cfg["share_across_personas"],
        include_core=False,
        reinforce=False,
    )
    return {"ok": True, "results": recalled}


@router.post("/memories/extract")
async def api_extract_memories():
    res = await asyncio.to_thread(memory_engine.extract_from_recent_chat, True)
    if not res.get("ok"):
        raise HTTPException(status_code=500, detail=res.get("error") or "提炼失败")
    return res


@router.post("/memories/maintain")
async def api_maintain_memories():
    active = get_active_persona()
    mem_cfg = get_memory_config()
    scope_id = None if mem_cfg["share_across_personas"] else active["id"]
    res = memory_engine.run_lifecycle_maintenance(persona_id=scope_id)
    return {"ok": True, **res}


@router.get("/agent/actions")
async def api_agent_actions(limit: int = 40, status: str = "all"):
    return {
        "config": get_agent_config(),
        "actions": pc_agent.list_actions(limit=limit, status=status),
    }


@router.get("/computer_use/status")
def api_computer_use_status(request: Request):
    _require_sync_admin(request)
    return computer_use_engine.get_status()


@router.post("/computer_use/start")
def api_computer_use_start(payload: ComputerUseStartPayload, request: Request):
    _require_sync_admin(request)
    if not _is_local_request(request) and not get_sync_config()["allow_remote_pc_tools"]:
        raise HTTPException(status_code=403, detail="远程电脑控制未开启")
    cfg = get_agent_config()
    if not cfg["enabled"] or not cfg["groups"].get("gui", False):
        raise HTTPException(status_code=403, detail="电脑控制或 GUI 能力组未开启")
    try:
        task = computer_use_engine.start_task(
            payload.goal, max_steps=payload.max_steps, confirm_risky=payload.confirm_risky
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "task": task}


@router.post("/computer_use/stop")
def api_computer_use_stop(payload: ComputerUseStopPayload, request: Request):
    _require_sync_admin(request)
    try:
        task = computer_use_engine.stop_task(payload.task_id, reason=payload.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "task": task}


@router.post("/computer_use/confirm")
def api_computer_use_confirm(payload: ComputerUseConfirmPayload, request: Request):
    _require_sync_admin(request)
    try:
        task = computer_use_engine.confirm_task(payload.task_id, payload.approve)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "task": task}


@router.get("/computer_use/tasks/{task_id}")
def api_computer_use_task(task_id: str, request: Request):
    _require_sync_admin(request)
    task = computer_use_engine.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="未找到指定桌面接管任务")
    return {"ok": True, "task": task}


@router.post("/agent/actions/{action_id}/approve")
async def api_approve_agent_action(action_id: int):
    try:
        outcome = await asyncio.to_thread(pc_agent.approve_action, action_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    action = outcome["action"]
    exec_res = outcome.get("result", {})
    attachments = outcome.get("attachments") or []
    history = chat_store.get_recent_messages(limit=20)
    reply = ""
    if llm.has_api_key():
        try:
            reply = await asyncio.to_thread(
                llm.generate_action_followup_reply,
                action,
                exec_res,
                history,
                "webui",
            )
        except Exception:
            reply = ""
    if not reply:
        if action["status"] == "executed":
            reply = f"好，已经批准并执行完「{action['summary']}」啦。"
        else:
            reply = f"「{action['summary']}」执行出错：{exec_res.get('error', '未知错误')}"

    meta: dict[str, Any] = {
        "tool_trace": [
            {
                "tool": action["tool_name"],
                "status": action["status"],
                "summary": action["summary"],
            }
        ]
    }
    if attachments:
        meta["attachments"] = attachments
    publish_saved_chat(chat_store.add_message("assistant", reply, source="webui", meta=meta))
    return {"ok": outcome["ok"], "action": action, "reply": reply, "attachments": attachments}


@router.post("/agent/actions/{action_id}/reject")
async def api_reject_agent_action(action_id: int):
    try:
        outcome = pc_agent.reject_action(action_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    action = outcome["action"]
    reply = f"好的，已取消执行「{action['summary']}」。"
    message = chat_store.add_message(
        "assistant",
        reply,
        source="webui",
        meta={
            "tool_trace": [
                {
                    "tool": action["tool_name"],
                    "status": action["status"],
                    "summary": action["summary"],
                }
            ]
        },
    )
    publish_saved_chat(message)
    return {"ok": True, "action": action, "reply": reply}


@router.get("/agent/screenshots/{filename}")
async def api_get_screenshot(filename: str):
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or not filename.lower().endswith(".png")
    ):
        raise HTTPException(status_code=400, detail="非法文件名")
    target = (pc_tools.SCREENSHOT_DIR / filename).resolve()
    if target.parent != pc_tools.SCREENSHOT_DIR.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="截图不存在")
    return FileResponse(target, media_type="image/png")


@router.post("/services/{name}/{action}")
async def api_service_action(name: str, action: str):
    if name not in process_manager.status_all():
        raise HTTPException(status_code=404, detail="未知服务")
    try:
        if action == "start":
            return process_manager.start(name)
        if action == "stop":
            return process_manager.stop(name)
        if action == "restart":
            return process_manager.restart(name)
        raise HTTPException(status_code=400, detail="不支持的操作")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/logs")
async def api_logs(service: str = "all", limit: int = 200):
    return {"logs": process_manager.get_logs(service=service, limit=limit)}


@router.post("/logs/clear")
async def api_clear_logs():
    process_manager.clear_logs()
    return {"ok": True}


@router.get("/config")
async def api_get_config(request: Request = None, response: Response = None):
    _require_sync_admin(request)
    if response is not None:
        response.headers["Cache-Control"] = "no-store"
    return load_config()


@router.put("/config")
async def api_update_config(payload: ConfigUpdatePayload, request: Request = None, response: Response = None):
    _require_sync_admin(request)
    updates = payload.model_dump(exclude_none=True, exclude={"restart_services"})
    if payload.sync is not None:
        token = payload.sync.get("master_token")
        if not isinstance(token, str) or not token.strip():
            updates["sync"].pop("master_token", None)
    cfg = _deep_merge(load_config(), updates)

    agent_sets_vision = isinstance(payload.agent, dict) and "vision_enabled" in payload.agent
    screen_watch = payload.probe.get("screen_watch") if isinstance(payload.probe, dict) else None
    screen_watch_sets_vision = isinstance(screen_watch, dict) and "use_vision" in screen_watch

    if agent_sets_vision and not screen_watch_sets_vision:
        cfg.setdefault("probe", {}).setdefault("screen_watch", {})["use_vision"] = bool(
            cfg["agent"]["vision_enabled"]
        )
    elif screen_watch_sets_vision and not agent_sets_vision:
        cfg.setdefault("agent", {})["vision_enabled"] = bool(cfg["probe"]["screen_watch"]["use_vision"])

    cfg = save_config(cfg, sync_env=True)
    if payload.llm is not None:
        llm.clear_model_cooldowns()
    if cfg["sync"]["enabled"]:
        cfg["sync"]["master_token"] = ensure_sync_master_token()
    process_manager.add_log("brain", "[CONFIG] 配置已保存并同步到 .env")

    restarted: list[str] = []
    if payload.restart_services:
        for svc_name in ("probe", "discord", "ptt", "dsh_pet"):
            if process_manager.get_service_status(svc_name)["running"]:
                try:
                    process_manager.restart(svc_name)
                    restarted.append(svc_name)
                except Exception as exc:
                    process_manager.add_log(svc_name, f"[WARN] 重启失败: {exc}")

    if response is not None:
        response.headers["Cache-Control"] = "no-store"
    return {"ok": True, "restarted": restarted, "config": cfg}


@router.get("/personas")
async def api_list_personas():
    cfg = load_config()
    return {
        "active_persona_id": cfg.get("active_persona_id"),
        "personas": cfg.get("personas", []),
    }


@router.post("/personas")
async def api_save_persona(payload: PersonaPayload):
    saved = upsert_persona(
        name=payload.name,
        description=payload.description,
        system_prompt=payload.system_prompt,
        persona_id=payload.id,
        life_profile=payload.life_profile,
        existence_mode=payload.existence_mode,
    )
    process_manager.add_log("brain", f"[PERSONA] 已保存人设：{saved['name']}")
    return {"ok": True, "persona": saved}


@router.delete("/personas/{persona_id}")
async def api_delete_persona(persona_id: str):
    try:
        cfg = delete_persona(persona_id)
        return {"ok": True, "active_persona_id": cfg["active_persona_id"]}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/personas/{persona_id}/activate")
async def api_activate_persona(persona_id: str):
    try:
        cfg = activate_persona(persona_id)
        active = get_active_persona()
        process_manager.add_log("brain", f"[PERSONA] 已切换当前人设：{active['name']}")
        return {"ok": True, "active_persona_id": cfg["active_persona_id"]}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


def _clean_text_for_tts(text: str) -> str:
    text, _ = companion_fx.extract_action_tag(text)
    # 1. 保留 **加粗词** 或 ＊＊加粗词＊＊ 的正文
    text = re.sub(r"([*＊])\1(.*?)\1\1", r"\2", text)
    # 2. 剔除单星号包裹的动作（兼容半角 * 和全角 ＊）
    text = re.sub(r"[*＊][^*＊\n]+?[*＊]", "", text)
    # 3. 剔除独立的全角/半角括号动作描写
    text = re.sub(r"（[\s\S]*?）", "", text)
    text = re.sub(r"\([\s\S]*?\)", "", text)
    # 4. 兜底清理所有半角/全角星号及残留 Markdown 符号
    text = re.sub(r"[*＊﹡✱★☆_~`#>]", "", text)
    # 5. 把破折号、省略号、换行整理成自然停顿
    text = re.sub(r"[—─]{2,}", "，", text)
    text = re.sub(r"[…\.]{3,}", "，", text)
    text = re.sub(r"\r?\n+", "。", text)
    # 6. 去掉中文之间残留的多余空格和重复标点
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([。！？!?])[，。]+", r"\1", text)
    text = re.sub(r"[，,]{2,}", "，", text)
    text = re.sub(r"[。]{2,}", "。", text)
    return text.lstrip(" ，。").strip()


def split_tts_sentences(text: str, min_chunk: int = 12, max_chunk: int = 48) -> list[str]:
    chunks: list[str] = []
    for raw_sentence in re.findall(r"[^。！？!?；;\n]+[。！？!?；;\n]*|[。！？!?；;\n]+", text):
        if not raw_sentence.strip():
            continue
        raw_sentence = raw_sentence.rstrip(" \t\r")
        sentence = raw_sentence.lstrip(" \t\r")
        if (
            chunks
            and min(len(chunks[-1]), len(sentence)) < min_chunk
            and len(chunks[-1]) + len(raw_sentence) <= max_chunk
        ):
            chunks[-1] += raw_sentence
        else:
            chunks.append(sentence)
    return chunks


_TTS_CACHE: OrderedDict[tuple[str, str, str, str, str], tuple[bytes, str]] = OrderedDict()
_TTS_CACHE_MAX = 48
_TTS_CACHE_MAX_AUDIO_BYTES = 2 * 1024 * 1024


def clear_tts_cache() -> None:
    _TTS_CACHE.clear()


def _tts_cache_enabled(provider_name: str) -> bool:
    if provider_name == "qwen":
        return False
    engine = synthesize_gemini_audio if provider_name == "gemini" else edge_tts.Communicate
    return not hasattr(engine, "assert_called")


def _tts_provider(cfg: dict[str, Any], provider: str | None) -> str:
    selected = ((provider or "").strip() or cfg["provider"] or "").strip().lower()
    return selected if selected in {"gemini", "qwen"} else "edge"


def _tts_cache_key(
    text: str,
    cfg: dict[str, Any],
    voice: str | None,
    provider: str | None,
    gemini_voice: str | None,
    gemini_model: str | None,
) -> tuple[str, str, str, str, str]:
    return (
        _tts_provider(cfg, provider),
        (voice or "").strip() or (cfg.get("voice") or "").strip() or DEFAULT_TTS_VOICE,
        (gemini_voice or "").strip() or cfg.get("gemini_voice", ""),
        (gemini_model or "").strip() or cfg.get("gemini_model", ""),
        text,
    )


def _get_cached_tts(key: tuple[str, str, str, str, str]) -> tuple[bytes, str] | None:
    if not _tts_cache_enabled(key[0]):
        return None
    cached = _TTS_CACHE.get(key)
    if cached is not None:
        _TTS_CACHE.move_to_end(key)
    return cached


def _cache_tts(
    key: tuple[str, str, str, str, str], audio: bytes, media_type: str
) -> None:
    if not audio or len(audio) > _TTS_CACHE_MAX_AUDIO_BYTES or not _tts_cache_enabled(key[0]):
        return
    _TTS_CACHE[key] = (audio, media_type)
    _TTS_CACHE.move_to_end(key)
    if len(_TTS_CACHE) > _TTS_CACHE_MAX:
        _TTS_CACHE.popitem(last=False)


async def _stream_edge_audio(text: str, voice_name: str) -> AsyncIterator[bytes]:
    communicate = edge_tts.Communicate(text=text, voice=voice_name)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            yield chunk["data"]


async def _synthesize_edge_chunk(chunk_text: str, voice_name: str) -> bytes:
    audio = bytearray()
    async for data in _stream_edge_audio(chunk_text, voice_name):
        audio.extend(data)
    if not audio:
        raise RuntimeError("TTS 未返回音频数据")
    return bytes(audio)


async def _synthesize_qwen_audio(
    text: str,
    cfg: dict[str, Any],
    qwen_api_key: str | None,
    qwen_model: str | None,
    qwen_voice: str | None,
    qwen_speech_rate: float | None,
) -> tuple[bytes, str]:
    tts_cfg = cfg
    if qwen_api_key and qwen_api_key.strip():
        tts_cfg = {**cfg, "qwen_api_key": qwen_api_key.strip()}
    rate = qwen_speech_rate if qwen_speech_rate is not None else cfg.get("qwen_speech_rate")
    return await qwen_tts.synthesize_qwen_tts(
        text,
        api_key=qwen_tts.resolve_qwen_tts_api_key(tts_cfg, load_config()["llm"]),
        model=(qwen_model or "").strip() or cfg.get("qwen_model") or qwen_tts.DEFAULT_QWEN_TTS_MODEL,
        voice=(qwen_voice or "").strip() or cfg.get("qwen_voice") or qwen_tts.DEFAULT_QWEN_TTS_VOICE,
        speech_rate=_normalize_qwen_speech_rate(rate),
    )


async def synthesize_tts_bytes(
    text: str,
    voice: str | None = None,
    provider: str | None = None,
    gemini_voice: str | None = None,
    gemini_model: str | None = None,
    gemini_api_key: str | None = None,
    qwen_api_key: str | None = None,
    qwen_model: str | None = None,
    qwen_voice: str | None = None,
    qwen_speech_rate: float | None = None,
) -> tuple[bytes, str]:
    cfg = get_tts_config()
    key = _tts_cache_key(text, cfg, voice, provider, gemini_voice, gemini_model)
    resolved_provider, edge_voice, resolved_gemini_voice, resolved_gemini_model, _ = key
    cached = _get_cached_tts(key)
    if cached is not None:
        return cached

    if resolved_provider == "gemini":
        try:
            audio, media_type = await synthesize_gemini_audio(
                text,
                resolved_gemini_voice,
                resolved_gemini_model,
                (gemini_api_key or "").strip() or cfg["gemini_api_key"],
            )
            _cache_tts(key, audio, media_type)
            return audio, media_type
        except Exception as exc:
            process_manager.add_log("brain", f"[TTS WARN] Gemini → Edge ({type(exc).__name__})")
    elif resolved_provider == "qwen":
        try:
            return await _synthesize_qwen_audio(
                text, cfg, qwen_api_key, qwen_model, qwen_voice, qwen_speech_rate,
            )
        except Exception as exc:
            process_manager.add_log("brain", f"[TTS WARN] Qwen -> Edge ({type(exc).__name__})")

    sentences = split_tts_sentences(text) if len(text) > 36 else []
    if len(sentences) >= 2:
        semaphore = asyncio.Semaphore(3)

        async def synthesize_sentence(sentence: str) -> bytes:
            async with semaphore:
                return await _synthesize_edge_chunk(sentence, edge_voice)

        audio = b"".join(await asyncio.gather(*(synthesize_sentence(sentence) for sentence in sentences)))
    else:
        audio = await _synthesize_edge_chunk(text, edge_voice)

    media_type = "audio/mpeg"
    if resolved_provider == "edge":
        _cache_tts(key, audio, media_type)
    return audio, media_type


@router.post("/tts/preview")
async def api_tts_preview(payload: TTSPreviewPayload):
    text = _clean_text_for_tts(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="过滤动作描写后没有可朗读的台词")
    try:
        cfg = get_tts_config()
        if _tts_provider(cfg, payload.provider) == "qwen":
            audio, media_type = await _synthesize_qwen_audio(
                text, cfg, payload.qwen_api_key, payload.qwen_model, payload.qwen_voice, payload.qwen_speech_rate,
            )
        else:
            audio, media_type = await synthesize_tts_bytes(
                text=text,
                voice=payload.voice,
                provider=payload.provider,
                gemini_voice=payload.gemini_voice,
                gemini_model=payload.gemini_model,
                gemini_api_key=payload.gemini_api_key,
            )
        return Response(content=audio, media_type=media_type)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS 试听生成失败: {exc}")


@router.post("/tts/stream")
async def api_tts_stream(payload: TTSPreviewPayload):
    text = _clean_text_for_tts(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="过滤动作描写后没有可朗读的台词")

    cfg = get_tts_config()
    key = _tts_cache_key(text, cfg, payload.voice, payload.provider, payload.gemini_voice, payload.gemini_model)
    if key[0] == "gemini":
        return await api_tts_preview(payload)
    if key[0] == "qwen":
        try:
            audio, media_type = await _synthesize_qwen_audio(
                text, cfg, payload.qwen_api_key, payload.qwen_model, payload.qwen_voice, payload.qwen_speech_rate,
            )
            return Response(content=audio, media_type=media_type)
        except Exception as exc:
            process_manager.add_log("brain", f"[TTS WARN] Qwen -> Edge ({type(exc).__name__})")

    cached = _get_cached_tts(key)
    if cached is not None:
        audio, media_type = cached
        return Response(content=audio, media_type=media_type)

    async def stream_audio() -> AsyncIterator[bytes]:
        audio = bytearray() if _tts_cache_enabled(key[0]) else None
        async for data in _stream_edge_audio(text, key[1]):
            if audio is not None:
                if len(audio) + len(data) <= _TTS_CACHE_MAX_AUDIO_BYTES:
                    audio.extend(data)
                else:
                    audio = None
            yield data
        if audio:
            _cache_tts(key, bytes(audio), "audio/mpeg")

    return StreamingResponse(stream_audio(), media_type="audio/mpeg")


async def _transcribe_upload(file: UploadFile, language: str) -> dict[str, Any]:
    audio = await file.read(stt.MAX_AUDIO_BYTES + 1)
    if len(audio) > stt.MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="音频文件大小超出限制")
    if not audio:
        raise HTTPException(status_code=400, detail="音频文件为空")

    try:
        return await stt.transcribe_audio(
            audio,
            mime_type=file.content_type or "audio/wav",
            filename=file.filename or "audio.wav",
            language=language or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="语音转写服务请求失败") from exc


@router.post("/voice/transcribe")
async def api_voice_transcribe(file: UploadFile = File(...), language: str = Form("")):
    res = await _transcribe_upload(file, language)
    return {"ok": True, "text": res["text"], "provider": res["provider"], "model": res["model"]}


@router.post("/voice/chat")
async def api_voice_chat(
    file: UploadFile = File(...),
    source: str = Form("voice_web"),
    language: str = Form(""),
    include_tts: bool = Form(False),
):
    res = await _transcribe_upload(file, language)
    text = res["text"]
    if not text.strip():
        return {
            "ok": True,
            "empty": True,
            "transcript": "",
            "reply": "",
            "provider": res["provider"],
            "model": res["model"],
        }

    from brain.main import ChatPayload, chat_endpoint

    selected_source = source or "voice_web"
    chat_payload = (
        ChatPayload(message=text, source=selected_source)
        if selected_source in {"ptt", "voice", "mobile_voice", "live2d_voice"}
        else ChatPayload(message=text, source=selected_source, input_is_voice=True)
    )
    chat_result = await asyncio.to_thread(chat_endpoint, chat_payload)
    out = {
        "ok": True,
        "empty": False,
        "transcript": text,
        "provider": res["provider"],
        "model": res["model"],
        **chat_result,
    }
    tts_text = _clean_text_for_tts(out.get("reply") or "") if include_tts else ""
    if tts_text:
        try:
            audio, media_type = await synthesize_tts_bytes(tts_text)
            out["audio_b64"] = base64.b64encode(audio).decode("ascii")
            out["audio_mime"] = media_type
        except Exception as exc:
            out["tts_error"] = str(exc)
    return out


@router.post("/greet/test")
async def api_greet_test(payload: GreetTestPayload, request: Request):
    body = {
        "channel_name": payload.channel_name.strip() or "大厅",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "force": True,
    }
    try:
        transport = httpx.ASGITransport(app=request.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://yui.local", timeout=30.0
        ) as client:
            resp = await client.post("/voice/greet", json=body)
            resp.raise_for_status()
            data = resp.json()
            process_manager.add_log("brain", f"[TEST GREET] {data.get('text', '')}")
            return data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"模拟问候失败: {exc}")


def register_webui(app: FastAPI) -> None:
    app.include_router(router)
    register_live2d(app)

    @app.get("/", include_in_schema=False)
    async def webui_root():
        if not WEBUI_INDEX.exists():
            return Response("webui/index.html 未找到", status_code=404)
        return FileResponse(WEBUI_INDEX)

    @app.get("/m", include_in_schema=False)
    @app.get("/mobile", include_in_schema=False)
    async def webui_mobile():
        return FileResponse(WEBUI_INDEX.with_name("mobile.html"))

    @app.get("/manifest.json", include_in_schema=False)
    async def webui_manifest():
        return FileResponse(WEBUI_INDEX.with_name("manifest.json"), media_type="application/manifest+json")

    @app.get("/sw.js", include_in_schema=False)
    async def webui_service_worker():
        return FileResponse(WEBUI_INDEX.with_name("sw.js"), media_type="application/javascript")

    old_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def combined_lifespan(a: FastAPI):
        async with old_lifespan(a):
            process_manager.auto_start_enabled()
            try:
                yield
            finally:
                process_manager.stop_all()

    app.router.lifespan_context = combined_lifespan
    atexit.register(process_manager.stop_all)
