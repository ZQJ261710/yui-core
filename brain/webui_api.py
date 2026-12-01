import re

import atexit
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import edge_tts
import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from brain.process_manager import process_manager
from brain.webui_store import (
    PROJECT_ROOT,
    activate_persona,
    delete_persona,
    get_active_persona,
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


class TTSPreviewPayload(BaseModel):
    text: str
    voice: str = "zh-CN-XiaoyiNeural"


class GreetTestPayload(BaseModel):
    channel_name: str = "大厅"


class ConfigUpdatePayload(BaseModel):
    llm: dict[str, Any] | None = None
    tts: dict[str, Any] | None = None
    discord: dict[str, Any] | None = None
    probe: dict[str, Any] | None = None
    restart_services: bool = False


router = APIRouter(prefix="/api", tags=["webui"])


@router.get("/status")
async def api_status():
    active = get_active_persona()
    return {
        "brain": {"running": True, "label": "Yui 大脑核心"},
        "services": process_manager.status_all(),
        "active_persona": {
            "id": active["id"],
            "name": active["name"],
            "description": active.get("description", ""),
        },
    }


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
    text = re.sub(r"（[\s\S]*?）", "", text)
    text = re.sub(r"\([\s\S]*?\)", "", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*[^*\n]+?\*", "", text)
    text = re.sub(r"[`#>]", "", text)
    return re.sub(r"\s+", " ", text).strip()


@router.post("/tts/preview")
async def api_tts_preview(payload: TTSPreviewPayload):
    text = _clean_text_for_tts(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="过滤动作描写后没有可朗读的台词")
    try:
        communicate = edge_tts.Communicate(text=text, voice=payload.voice.strip())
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
