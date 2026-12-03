import asyncio
import base64
import uuid
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()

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
    reminder_engine,
    time_utils,
    voice_policy,
    weather_engine,
)
from brain.proactive_engine import proactive_engine
from brain.process_manager import process_manager
from brain.screen_watcher import screen_watcher
from brain.webui_api import (
    _is_local_request,
    authenticate_sync_token,
    publish_chat_by_id,
    publish_saved_chat,
    register_webui,
    run_proactive_chime,
    sync_request_token,
)
from brain.webui_store import (
    get_active_persona,
    get_companion_fx_config,
    get_cooldown_minutes,
    get_memory_config,
    get_proactive_config,
    get_screen_watch_config,
    get_smart_voice_config,
    get_sync_config,
    get_weather_config,
)

COOLDOWN_MINUTES = 10
_IS_REMOTE_REQUEST = ContextVar("yui_remote_request", default=False)
_SYNC_DEVICE: ContextVar[dict[str, Any] | None] = ContextVar("yui_sync_device", default=None)
_SYNC_PUBLIC_PATHS = {
    "/health", "/", "/m", "/mobile", "/live2d", "/manifest.json", "/sw.js",
    "/api/sync/pair", "/api/sync/auth/status", "/api/sync/auth/login", "/api/sync/auth/logout",
}


async def _life_scheduler_loop() -> None:
    try:
        await asyncio.sleep(3)
        while True:
            try:
                recent_chat = chat_store.get_recent_messages(limit=8)
                user_state = db.get_user_state()
                await asyncio.to_thread(
                    life_engine.ensure_life_up_to_date,
                    False,
                    recent_chat,
                    user_state,
                )
                await asyncio.to_thread(memory_engine.run_lifecycle_maintenance)
            except Exception as exc:
                process_manager.add_log("brain", f"[LIFE WARN] 定时推演异常: {exc}")
            await asyncio.sleep(600)
    except asyncio.CancelledError:
        raise


async def _proactive_scheduler_loop() -> None:
    while True:
        await asyncio.sleep(20)
        try:
            await asyncio.to_thread(run_proactive_chime, False)
        except Exception as exc:
            process_manager.add_log("brain", f"[PROACTIVE WARN] Scheduler: {type(exc).__name__}")


async def _reminder_scheduler_loop() -> None:
    while True:
        await asyncio.sleep(10)
        try:
            fired = await asyncio.to_thread(reminder_engine.fire_due_reminders)
            for item in fired:
                await asyncio.to_thread(publish_chat_by_id, item["message_id"])
        except Exception as exc:
            process_manager.add_log("brain", f"[REMINDER WARN] Scheduler: {exc}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    chat_store.init_chat_db()
    emotion_engine.init_emotion_db()
    bond_engine.init_bond_db()
    life_engine.init_life_db()
    memory_engine.init_memory_db()
    pc_agent.init_agent_db()
    reminder_engine.init_reminder_db()
    device_hub.init_devices_db()
    life_task = asyncio.create_task(_life_scheduler_loop())
    proactive_task = asyncio.create_task(_proactive_scheduler_loop())
    reminder_task = asyncio.create_task(_reminder_scheduler_loop())
    try:
        yield
    finally:
        life_task.cancel()
        proactive_task.cancel()
        reminder_task.cancel()
        with suppress(asyncio.CancelledError):
            await life_task
        with suppress(asyncio.CancelledError):
            await proactive_task
        with suppress(asyncio.CancelledError):
            await reminder_task
        with suppress(Exception):
            device_hub.close_all_event_subscribers()
        with suppress(Exception):
            process_manager.stop_all()
        with suppress(Exception):
            from brain.tunnel_manager import tunnel_manager

            tunnel_manager.stop()


app = FastAPI(title="Yui-Core Brain", version="0.1.0", lifespan=lifespan)
register_webui(app)


@app.middleware("http")
async def enforce_cross_device_auth(request: Request, call_next):
    remote = not _is_local_request(request)
    device = None
    if remote:
        path = request.url.path
        if path not in _SYNC_PUBLIC_PATHS and not path.startswith(("/static/", "/live2d/")):
            sync = get_sync_config()
            if not sync["enabled"]:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "跨设备共享未开启，请先在本机控制台开启"},
                )
            authenticated, device = authenticate_sync_token(sync_request_token(request), sync)
            if not authenticated:
                return JSONResponse(status_code=401, content={"detail": "需要跨设备配对或访问令牌"})
            request.state.sync_device = device

    remote_context = _IS_REMOTE_REQUEST.set(remote)
    device_context = _SYNC_DEVICE.set(device)
    try:
        return await call_next(request)
    finally:
        _SYNC_DEVICE.reset(device_context)
        _IS_REMOTE_REQUEST.reset(remote_context)


@app.middleware("http")
async def add_utf8_charset(request: Request, call_next):
    response = await call_next(request)
    if response.headers.get("content-type", "").lower() == "application/json":
        response.headers["content-type"] = "application/json; charset=utf-8"
    return response


class HeartbeatPayload(BaseModel):
    process_name: str
    window_title: str
    timestamp: Optional[str] = None
    device_id: Optional[str] = None
    device_name: Optional[str] = None
    device_type: Optional[str] = None
    platform: Optional[str] = None
    battery_pct: Optional[int] = None
    charging: Optional[bool] = None
    network: Optional[str] = None
    location_hint: Optional[str] = None
    capabilities: Optional[list[str]] = None


class EventPayload(BaseModel):
    event: Literal["USER_LEFT_PC", "USER_RETURNED_PC"]
    idle_seconds: int = 0
    timestamp: Optional[str] = None


class GreetPayload(BaseModel):
    channel_name: str = "private-room"
    timestamp: Optional[str] = None
    force: bool = False


class UserImageAttachment(BaseModel):
    data_b64: str
    mime_type: str = "image/png"
    filename: str = "image.png"


class ChatPayload(BaseModel):
    message: str = ""
    source: str = "webui"
    input_is_voice: bool = False
    channel_name: str = ""
    images: list[UserImageAttachment] = []
    device_id: Optional[str] = None
    device_name: Optional[str] = None


@app.get("/health")
def health():
    return {"ok": True, "state": db.get_user_state()}


@app.post("/pc/heartbeat")
def pc_heartbeat(payload: HeartbeatPayload):
    ts = payload.timestamp or db.to_iso_utc()
    db.log_activity(payload.process_name, payload.window_title, ts)
    device = _SYNC_DEVICE.get()
    device_hub.init_devices_db()
    device_hub.upsert_device_heartbeat(
        device["device_id"] if device else (payload.device_id or "local_pc"),
        name=payload.device_name or (device["name"] if device else get_sync_config()["local_device_name"]),
        device_type=device["device_type"] if device else (payload.device_type or "windows_pc"),
        platform=payload.platform,
        current_app=payload.process_name,
        window_title=payload.window_title,
        battery_pct=payload.battery_pct,
        charging=payload.charging,
        network=payload.network or "",
        location_hint=payload.location_hint or "",
        capabilities=payload.capabilities,
    )
    try:
        proactive_engine.on_heartbeat(payload.process_name, payload.window_title)
    except Exception as exc:
        process_manager.add_log("brain", f"[PROACTIVE WARN] Heartbeat: {type(exc).__name__}")
    try:
        if not get_proactive_config()["enabled"]:
            screen_watcher.maybe_schedule_observation(payload.process_name, payload.window_title)
    except Exception:
        pass
    return {"ok": True}


@app.post("/pc/event")
def pc_event(payload: EventPayload):
    ts = payload.timestamp or db.to_iso_utc()
    if payload.event == "USER_LEFT_PC":
        db.set_user_away(ts)
        logs = db.get_recent_activities(minutes=60)
        summary = llm.summarize_activities(logs) if logs else ""
        if summary:
            db.add_memory(summary, memory_type="short_term", created_at=ts)
        memory_engine.maybe_schedule_extraction(force_min_messages=4)
        return {"ok": True, "summary": summary}

    away_seconds = payload.idle_seconds
    if payload.event == "USER_RETURNED_PC" and away_seconds < 300:
        # Older probes report time since the input that marked the user's return.
        with suppress(Exception):
            state = db.get_user_state()
            if state.get("status") == "AWAY" and state.get("last_left_at"):
                elapsed = db.parse_iso_utc(ts) - db.parse_iso_utc(state["last_left_at"])
                away_seconds = max(away_seconds, int(elapsed.total_seconds()))
    db.set_user_returned(ts)
    if payload.event == "USER_RETURNED_PC":
        try:
            proactive_engine.on_user_returned(away_seconds)
        except Exception as exc:
            process_manager.add_log("brain", f"[PROACTIVE WARN] PC return: {type(exc).__name__}")
    return {"ok": True, "summary": ""}


@app.post("/voice/greet")
def voice_greet(payload: GreetPayload):
    if not payload.force and get_screen_watch_config()["sleep_mode"]:
        return {"should_speak": False, "reason": "sleep_mode", "text": ""}
    now = db.now_utc()
    ts = payload.timestamp or db.to_iso_utc(now)
    state = db.get_user_state()

    cooldown = get_cooldown_minutes(COOLDOWN_MINUTES)
    if not payload.force and cooldown > 0 and state.get("last_greeted_at"):
        last_greet = db.parse_iso_utc(state["last_greeted_at"])
        if now - last_greet < timedelta(minutes=cooldown):
            return {"should_speak": False, "reason": "cooldown", "text": ""}

    latest_mem = db.get_latest_short_term_memory(minutes=120)
    summary = latest_mem["content"] if latest_mem else None
    recent_logs = [] if summary else db.get_recent_activities(minutes=60)
    history = chat_store.get_recent_messages(limit=20)
    last_msg = history[-1] if history else None
    now_loc = time_utils.now_local()
    active_persona = get_active_persona()
    emotion_state = emotion_engine.get_emotion_state(active_persona["id"], now=now_loc)
    emotion_context = emotion_engine.format_emotion_context_block(emotion_state, now_loc)
    bond_context = bond_engine.format_bond_context_block(active_persona["id"], now=now_loc)

    life_state, life_events = life_engine.ensure_life_up_to_date(
        force=False,
        recent_chat=history[-8:],
        user_state=state,
    )
    time_context = time_utils.build_time_awareness_block(
        now_loc, state, last_msg, latest_mem
    )
    life_context = life_engine.format_life_context_block(
        life_state, life_events, now_loc
    )

    memory_context = ""
    mem_cfg = get_memory_config()
    if mem_cfg["enabled"]:
        query_parts = [summary or "", payload.channel_name]
        for item in history[-2:]:
            if item.get("content"):
                query_parts.append(str(item["content"]))
        recalled = memory_engine.recall_memories(
            query=" ".join(query_parts),
            persona_id=active_persona["id"],
            top_k=mem_cfg["recall_top_k"],
            share_across_personas=mem_cfg["share_across_personas"],
            include_core=True,
            reinforce=True,
            now=now_loc,
        )
        memory_context = memory_engine.format_memory_context_block(recalled, now_loc)

    greeting = llm.generate_greeting(
        summary=summary,
        recent_logs=recent_logs,
        channel_name=payload.channel_name,
        history=history,
        time_context=time_context,
        life_context=life_context,
        memory_context=memory_context,
        emotion_context=emotion_context,
        bond_context=bond_context,
    )
    db.update_last_greeted(ts)

    if greeting:
        message = chat_store.add_message(
            "assistant",
            greeting,
            source="voice_greet",
            meta={"channel_name": payload.channel_name},
        )
        publish_saved_chat(message)
        process_manager.add_log("brain", f"[GREET:{payload.channel_name}] {greeting}")
        return {"should_speak": True, "reason": "ok", "text": greeting}

    return {"should_speak": False, "reason": "empty", "text": ""}


def _save_user_images(
    images: list[UserImageAttachment],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    mime_extensions = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
    }
    extension_mimes = {ext: mime for mime, ext in mime_extensions.items()}
    extension_mimes[".jpeg"] = "image/jpeg"
    max_bytes = 10 * 1024 * 1024
    max_encoded_length = 4 * ((max_bytes + 2) // 3)
    validated_images: list[tuple[str, str, bytes]] = []

    for image in images[:4]:
        mime_type = image.mime_type.split(";", 1)[0].strip().lower()
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        if mime_type not in mime_extensions:
            mime_type = extension_mimes.get(Path(image.filename).suffix.lower(), "")
        if not mime_type:
            raise ValueError("不支持的图片类型")

        clean_b64 = image.data_b64.strip()
        if len(clean_b64) > max_encoded_length:
            raise ValueError("单张图片不能超过 10 MiB")
        try:
            data = base64.b64decode(clean_b64, validate=True)
        except ValueError as exc:
            raise ValueError("图片 Base64 编码无效") from exc
        if not data:
            raise ValueError("图片数据不能为空")
        if len(data) > max_bytes:
            raise ValueError("单张图片不能超过 10 MiB")
        validated_images.append((mime_type, clean_b64, data))

    llm_images: list[dict[str, str]] = []
    saved_attachments: list[dict[str, Any]] = []
    if validated_images:
        pc_tools.SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for mime_type, clean_b64, data in validated_images:
        ext = mime_extensions[mime_type]
        path = pc_tools.SCREENSHOT_DIR / f"upload_{uuid.uuid4().hex}{ext}"
        path.write_bytes(data)
        llm_images.append({"mime_type": mime_type, "data_b64": clean_b64})
        saved_attachments.append({
            "type": "image",
            "path": str(path),
            "filename": path.name,
            "url": f"/api/agent/screenshots/{path.name}",
        })
    return llm_images, saved_attachments


@app.post("/chat")
def chat_endpoint(payload: ChatPayload):
    try:
        llm_images, saved_attachments = _save_user_images(payload.images)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    user_text = payload.message.strip()
    if not user_text and not llm_images:
        raise HTTPException(status_code=400, detail="消息不能为空")
    if not user_text:
        user_text = "（发送了图片）"
    user_meta = {"attachments": saved_attachments} if saved_attachments else {}
    device = _SYNC_DEVICE.get()
    device_meta = {
        key: value
        for key, value in {
            "device_id": device["device_id"] if device else payload.device_id,
            "device_name": device["name"] if device else payload.device_name,
        }.items()
        if value
    }
    user_meta.update(device_meta)
    allow_pc_tools = (
        not _IS_REMOTE_REQUEST.get() or get_sync_config()["allow_remote_pc_tools"]
    )

    proactive_engine.on_user_message()
    history = chat_store.get_recent_messages(limit=20)
    now_loc = time_utils.now_local()
    active_persona = get_active_persona()
    emotion_state = emotion_engine.on_user_message(active_persona["id"], user_text, now=now_loc)
    user_mood = emotion_engine.detect_user_mood(user_text, now=now_loc)
    empathy_context = emotion_engine.format_user_empathy_block(user_mood, emotion_state, now=now_loc)
    bond_engine.record_chat_interaction(
        active_persona["id"], user_text=user_text, user_mood=user_mood, now=now_loc,
    )

    def decide_voice(reply: str, action: str = "") -> dict[str, Any]:
        return voice_policy.decide_voice_reply(
            user_text=payload.message,
            reply_text=reply,
            source=payload.source,
            input_is_voice=payload.input_is_voice,
            emotion_label=str(emotion_state.get("emotion_label", "")),
            action=action,
            config=get_smart_voice_config(),
            session_key=payload.device_id or payload.channel_name or payload.source,
        )

    # Check if user is replying to approve or reject a pending high-risk PC action
    confirm_intent = pc_agent.parse_confirmation_intent(user_text) if allow_pc_tools else None
    if confirm_intent:
        pending = pc_agent.get_latest_pending_action()
        if pending is not None:
            if confirm_intent == "approve":
                outcome = pc_agent.approve_action(pending["id"])
            else:
                outcome = pc_agent.reject_action(pending["id"])

            action = outcome["action"]
            exec_res = outcome.get("result", {})
            attachments = outcome.get("attachments") or []
            tool_trace = [
                {
                    "tool": action["tool_name"],
                    "status": action["status"],
                    "summary": action["summary"],
                }
            ]

            try:
                reply = llm.generate_action_followup_reply(
                    action=action,
                    exec_result=exec_res,
                    history=history,
                    source=payload.source,
                )
            except Exception:
                reply = ""

            if not reply:
                if action["status"] == "executed":
                    reply = f"好，已经帮你执行完「{action['summary']}」啦。"
                elif action["status"] == "rejected":
                    reply = f"嗯，那「{action['summary']}」我就先取消不执行了。"
                else:
                    reply = f"「{action['summary']}」执行时出了点问题：{exec_res.get('error', '未知错误')}"

            voice_meta = decide_voice(reply)
            bot_meta = {**device_meta, "tool_trace": tool_trace}
            if attachments:
                bot_meta["attachments"] = attachments
            user_msg = chat_store.add_message(
                "user", user_text, source=payload.source, meta=user_meta or None
            )
            publish_saved_chat(user_msg)
            bot_msg = chat_store.add_message("assistant", reply, source=payload.source, meta=bot_meta)
            publish_saved_chat({**bot_msg, "voice": voice_meta})
            process_manager.add_log("brain", f"[CHAT:{payload.source}] 你: {user_text}")
            process_manager.add_log("brain", f"[CHAT:{payload.source}] AI: {reply}")
            return {
                "ok": True,
                "reply": reply,
                "voice": voice_meta,
                "action": "",
                "attachments": attachments,
                "pending_actions": [],
                "tool_trace": tool_trace,
                "user_message": user_msg,
                "assistant_message": bot_msg,
            }

    state = db.get_user_state()
    latest_mem = db.get_latest_short_term_memory(minutes=120)
    summary = latest_mem["content"] if latest_mem else None
    recent_logs = db.get_recent_activities(minutes=30)
    last_msg = history[-1] if history else None
    emotion_context = emotion_engine.format_emotion_context_block(emotion_state, now_loc)
    bond_context = bond_engine.format_bond_context_block(active_persona["id"], now=now_loc)

    life_state, life_events = life_engine.ensure_life_up_to_date(
        force=False,
        recent_chat=history[-8:],
        user_state=state,
    )
    time_context = time_utils.build_time_awareness_block(
        now_loc, state, last_msg, latest_mem
    )
    life_context = life_engine.format_life_context_block(
        life_state, life_events, now_loc
    )

    weather_context = ""
    try:
        w_cfg = get_weather_config()
        if w_cfg["enabled"]:
            weather = weather_engine.get_weather(city=w_cfg["city"], auto_ip=w_cfg["auto_ip"])
            weather_context = weather_engine.format_weather_context_block(weather)
    except Exception:
        weather_context = ""

    memory_context = ""
    mem_cfg = get_memory_config()
    if mem_cfg["enabled"]:
        recall_query = user_text
        if len(user_text) < 12:
            prev_user = next(
                (m["content"] for m in reversed(history) if m.get("role") == "user" and m.get("content")),
                "",
            )
            if prev_user:
                recall_query = f"{prev_user} {user_text}"
        recalled = memory_engine.recall_memories(
            query=recall_query,
            persona_id=active_persona["id"],
            top_k=mem_cfg["recall_top_k"],
            share_across_personas=mem_cfg["share_across_personas"],
            include_core=True,
            reinforce=True,
            now=now_loc,
        )
        memory_context = memory_engine.format_memory_context_block(recalled, now_loc)

    active_tools = pc_agent.get_active_tools() if allow_pc_tools else None

    try:
        gen_res = llm.generate_chat_reply_with_tools(
            user_message=user_text,
            history=history,
            summary=summary,
            recent_logs=recent_logs,
            source=payload.source,
            time_context=time_context,
            life_context=life_context,
            memory_context=memory_context,
            emotion_context=emotion_context,
            bond_context=bond_context,
            empathy_context=empathy_context,
            weather_context=weather_context,
            tools=active_tools,
            tool_executor=lambda name, args: pc_agent.handle_tool_call(
                name, args, source=payload.source
            ),
            user_images=llm_images,
            allow_pc_tools=allow_pc_tools,
        )
    except Exception as exc:
        process_manager.add_log("brain", f"[CHAT ERROR] {exc}")
        raise HTTPException(status_code=500, detail=f"生成回复失败: {exc}")

    reply = (gen_res.get("reply") or "").strip()
    clean_reply, explicit_action = companion_fx.extract_action_tag(reply)
    reply = clean_reply or reply
    action = explicit_action or companion_fx.infer_action_from_emotion(
        emotion_state.get("emotion_label", "")
    )
    if not reply:
        reply = "（刚才走神了一下，你再说一遍？）"

    attachments = gen_res.get("attachments") or []
    fx_cfg = get_companion_fx_config()
    if not attachments and fx_cfg["stickers_enabled"]:
        sticker = companion_fx.maybe_pick_sticker(action, emotion_state)
        if sticker and (
            payload.source != "discord"
            or Path(sticker.get("path") or "").suffix.casefold() in {".png", ".jpg", ".gif", ".webp"}
        ):
            attachments = [sticker]
    pending_actions = gen_res.get("pending_actions") or []
    tool_trace = gen_res.get("tool_trace") or []

    voice_meta = decide_voice(reply, action)
    bot_meta = dict(device_meta)
    if action:
        bot_meta["action"] = action
    if attachments:
        bot_meta["attachments"] = attachments
    if pending_actions:
        bot_meta["pending_actions"] = pending_actions
    if tool_trace:
        bot_meta["tool_trace"] = tool_trace

    user_msg = chat_store.add_message(
        "user", user_text, source=payload.source, meta=user_meta or None
    )
    publish_saved_chat(user_msg)
    bot_msg = chat_store.add_message(
        "assistant", reply, source=payload.source, meta=bot_meta or None
    )
    publish_saved_chat({**bot_msg, "voice": voice_meta})
    process_manager.add_log("brain", f"[CHAT:{payload.source}] 你: {user_text}")
    process_manager.add_log("brain", f"[CHAT:{payload.source}] AI: {reply}")
    memory_engine.maybe_schedule_extraction(user_text=user_text)
    with suppress(Exception):
        bond_engine.maybe_schedule_auto_letter(
            active_persona,
            user_mood=user_mood,
            on_created=lambda letter: device_hub.publish_event("bond_letter", {"letter": letter}),
            now=now_loc,
        )

    return {
        "ok": True,
        "reply": reply,
        "voice": voice_meta,
        "attachments": attachments,
        "pending_actions": pending_actions,
        "tool_trace": tool_trace,
        "user_message": user_msg,
        "assistant_message": bot_msg,
        "action": action,
    }


@app.get("/chat/history")
def chat_history(limit: int = 50, after_id: Optional[int] = None):
    safe_limit = min(max(1, limit), 200)
    if after_id is not None:
        return {"messages": chat_store.get_messages_after(after_id, limit=safe_limit)}
    return {"messages": chat_store.get_recent_messages(limit=safe_limit)}


@app.post("/chat/clear")
def chat_clear():
    chat_store.clear_messages()
    process_manager.add_log("brain", "[CHAT] 已清空对话记忆")
    return {"ok": True}
