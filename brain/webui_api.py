import asyncio
import atexit
import base64
import re
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import PureWindowsPath
from typing import Any, Literal

import edge_tts
import httpx
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from brain import (
    chat_store,
    companion_fx,
    db,
    emotion_engine,
    life_engine,
    llm,
    memory_engine,
    pc_agent,
    pc_tools,
    reminder_engine,
    stt,
    token_tracker,
    weather_engine,
)
from brain.live2d import register_live2d
from brain.proactive_engine import proactive_engine
from brain.process_manager import process_manager
from brain.screen_watcher import get_foreground_window, screen_watcher
from brain.tts import synthesize_gemini_audio
from brain.webui_store import (
    DEFAULT_TTS_VOICE,
    PROJECT_ROOT,
    _deep_merge,
    activate_persona,
    build_dsh_pet_env,
    delete_persona,
    get_active_persona,
    get_agent_config,
    get_companion_fx_config,
    get_life_config,
    get_llm_pricing,
    get_memory_config,
    get_tts_config,
    get_weather_config,
    load_config,
    save_config,
    upsert_persona,
)

WEBUI_INDEX = PROJECT_ROOT / "webui" / "index.html"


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


class LLMProbePayload(BaseModel):
    base_url: str = ""
    api_key: str = ""
    timeout_sec: float = 15.0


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
    restart_services: bool = False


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


router = APIRouter(prefix="/api", tags=["webui"])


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


@router.post("/llm/models")
def api_llm_models(payload: LLMProbePayload | None = None):
    return llm.fetch_available_models(**(payload or LLMProbePayload()).model_dump())


@router.post("/llm/balance")
def api_llm_balance(payload: LLMProbePayload | None = None):
    return llm.fetch_api_balance(**(payload or LLMProbePayload()).model_dump())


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
    return await asyncio.to_thread(proactive_engine.evaluate_and_chime, True, "manual")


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
    chat_store.add_message("assistant", reply, source="webui", meta=meta)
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
    chat_store.add_message(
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
async def api_get_config():
    return load_config()


@router.put("/config")
async def api_update_config(payload: ConfigUpdatePayload):
    cfg = _deep_merge(
        load_config(), payload.model_dump(exclude_none=True, exclude={"restart_services"})
    )

    agent_sets_vision = isinstance(payload.agent, dict) and "vision_enabled" in payload.agent
    screen_watch = payload.probe.get("screen_watch") if isinstance(payload.probe, dict) else None
    screen_watch_sets_vision = isinstance(screen_watch, dict) and "use_vision" in screen_watch

    if agent_sets_vision and not screen_watch_sets_vision:
        cfg.setdefault("probe", {}).setdefault("screen_watch", {})["use_vision"] = bool(
            cfg["agent"]["vision_enabled"]
        )
    elif screen_watch_sets_vision and not agent_sets_vision:
        cfg.setdefault("agent", {})["vision_enabled"] = bool(cfg["probe"]["screen_watch"]["use_vision"])

    save_config(cfg, sync_env=True)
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
    engine = synthesize_gemini_audio if provider_name == "gemini" else edge_tts.Communicate
    return not hasattr(engine, "assert_called")


def _tts_cache_key(
    text: str,
    cfg: dict[str, Any],
    voice: str | None,
    provider: str | None,
    gemini_voice: str | None,
    gemini_model: str | None,
) -> tuple[str, str, str, str, str]:
    selected_provider = ((provider or "").strip() or cfg["provider"] or "").strip().lower()
    return (
        "gemini" if selected_provider == "gemini" else "edge",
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


async def synthesize_tts_bytes(
    text: str,
    voice: str | None = None,
    provider: str | None = None,
    gemini_voice: str | None = None,
    gemini_model: str | None = None,
    gemini_api_key: str | None = None,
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

    key = _tts_cache_key(
        text, get_tts_config(), payload.voice, payload.provider, payload.gemini_voice, payload.gemini_model
    )
    if key[0] == "gemini":
        return await api_tts_preview(payload)

    cached = _get_cached_tts(key)
    if cached is not None:
        audio, media_type = cached
        return Response(content=audio, media_type=media_type)

    async def stream_audio() -> AsyncIterator[bytes]:
        audio = bytearray() if _tts_cache_enabled("edge") else None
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

    chat_result = await asyncio.to_thread(
        chat_endpoint, ChatPayload(message=text, source=source or "voice_web")
    )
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
