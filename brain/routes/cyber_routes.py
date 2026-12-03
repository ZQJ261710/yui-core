import asyncio

from fastapi import APIRouter, HTTPException

from brain import llm, webui_store
from brain.cyber import autonomy, inner_mind
from brain.cyber.event_bus import event_bus

router = APIRouter(prefix="/cyber", tags=["cyber"])


@router.get("/state")
def api_cyber_state():
    active = webui_store.get_active_persona()
    return {"ok": True, **inner_mind.get_mind_snapshot(active["id"])}


@router.get("/stream")
def api_cyber_stream():
    active = webui_store.get_active_persona()
    return {"ok": True, "stream": inner_mind.list_stream(active["id"]), "events": event_bus.recent()}


@router.get("/discoveries")
def api_cyber_discoveries(only_unshared: bool = False):
    active = webui_store.get_active_persona()
    return {
        "ok": True,
        "discoveries": inner_mind.list_discoveries(active["id"], only_unshared=only_unshared),
    }


@router.post("/discoveries/{discovery_id}/share")
def api_cyber_share_discovery(discovery_id: int):
    discovery = inner_mind.mark_discovery_shared(discovery_id)
    if discovery is None:
        raise HTTPException(404, "未找到该发现")
    return {"ok": True, "discovery": discovery}


@router.get("/impressions")
def api_cyber_impressions():
    active = webui_store.get_active_persona()
    return {"ok": True, "impressions": inner_mind.list_impressions(active["id"])}


@router.delete("/impressions/{impression_id}")
def api_cyber_delete_impression(impression_id: int):
    if not inner_mind.delete_impression(impression_id):
        raise HTTPException(404, "未找到该印象")
    return {"ok": True}


@router.get("/journal")
def api_cyber_journal():
    active = webui_store.get_active_persona()
    return {"ok": True, "journal": inner_mind.list_journal(active["id"])}


@router.post("/explore")
async def api_cyber_explore():
    if not llm.has_api_key():
        raise HTTPException(400, "请先配置 LLM API Key")
    active = webui_store.get_active_persona()
    return await asyncio.to_thread(autonomy.explore_cyber_world, active, force=True)


@router.post("/reflect")
async def api_cyber_reflect():
    if not llm.has_api_key():
        raise HTTPException(400, "请先配置 LLM API Key")
    active = webui_store.get_active_persona()
    return await asyncio.to_thread(autonomy.run_daily_reflection, active, force=True)
