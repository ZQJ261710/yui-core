import asyncio
import atexit
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import edge_tts
import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from brain import chat_store, db, life_engine
from brain.live2d import register_live2d
from brain.process_manager import process_manager
from brain.webui_store import (
    DEFAULT_TTS_VOICE,
    PROJECT_ROOT,
    activate_persona,
    delete_persona,
    get_active_persona,
    get_life_config,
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


class TTSPreviewPayload(BaseModel):
    text: str
    voice: str | None = None


class GreetTestPayload(BaseModel):
    channel_name: str = "大厅"


class ConfigUpdatePayload(BaseModel):
    llm: dict[str, Any] | None = None
    tts: dict[str, Any] | None = None
    discord: dict[str, Any] | None = None
    probe: dict[str, Any] | None = None
    life: dict[str, Any] | None = None
    restart_services: bool = False


router = APIRouter(prefix="/api", tags=["webui"])


@router.get("/status")
async def api_status():
    active = get_active_persona()
    life_state = life_engine.get_life_state(active["id"])
    life_events = life_engine.get_recent_life_events(active["id"], limit=5, hours=24)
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
    }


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


@router.post("/services/{name}/{action}")
async def api_service_action(name: str, action: str):
    if name not in ("probe", "discord"):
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
    cfg = load_config()
    if payload.llm is not None:
        cfg["llm"].update(payload.llm)
    if payload.tts is not None:
        cfg["tts"].update(payload.tts)
    if payload.discord is not None:
        cfg["discord"].update(payload.discord)
    if payload.probe is not None:
        cfg["probe"].update(payload.probe)
    if payload.life is not None:
        cfg.setdefault("life", {}).update(payload.life)

    save_config(cfg, sync_env=True)
    process_manager.add_log("brain", "[CONFIG] 配置已保存并同步到 .env")

    restarted: list[str] = []
    if payload.restart_services:
        for svc_name in ("probe", "discord"):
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


@router.post("/tts/preview")
async def api_tts_preview(payload: TTSPreviewPayload):
    text = _clean_text_for_tts(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="过滤动作描写后没有可朗读的台词")
    try:
        voice = (payload.voice or "").strip()
        if not voice:
            saved_voice = load_config()["tts"].get("voice")
            voice = saved_voice.strip() if isinstance(saved_voice, str) else ""
        communicate = edge_tts.Communicate(text=text, voice=voice or DEFAULT_TTS_VOICE)
        chunks = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.extend(chunk["data"])
        if not chunks:
            raise RuntimeError("TTS 未返回音频数据")
        return Response(content=bytes(chunks), media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS 试听生成失败: {exc}")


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
