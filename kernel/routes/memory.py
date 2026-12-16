"""Per-user long-term memory CRUD and semantic/lexical recall routes."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from kernel.schemas import MemoryCreateRequest, MemoryRecallRequest, MemoryUpdateRequest

router = APIRouter(prefix="/v1", tags=["memory"])


def _runtime(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return rt


@router.get("/memory")
async def list_memories(
    request: Request,
    user_id: str = Query(default="owner"),
    persona_id: Optional[str] = Query(default=None),
    status: str = Query(default="all"),
    category: str = Query(default="all"),
    share_across_personas: bool = Query(default=False),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    profile = rt.repo.get_or_create_profile(
        clean_user,
        default_persona_id=rt.config.default_persona_id,
        default_timezone=rt.config.timezone,
    )
    active_pid = (persona_id or "").strip() or str(
        profile.get("active_persona_id") or rt.config.default_persona_id
    )
    items = rt.memory.list_memories(
        clean_user,
        persona_id=active_pid,
        status=status,
        category=category,
        share_across_personas=share_across_personas,
    )
    stats = rt.memory.get_stats(
        clean_user, active_pid, share_across_personas=share_across_personas
    )
    return {"ok": True, "user_id": clean_user, "memories": items, "stats": stats}


@router.post("/memory")
async def create_memory(req: MemoryCreateRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), req.user_id)
    profile = rt.repo.get_or_create_profile(
        clean_user,
        default_persona_id=rt.config.default_persona_id,
        default_timezone=rt.config.timezone,
    )
    pid = (req.persona_id or "").strip() or str(
        profile.get("active_persona_id") or rt.config.default_persona_id
    )
    try:
        item = rt.memory.create_memory(
            clean_user,
            pid,
            content=req.content,
            category=req.category,
            keywords=req.keywords,
            importance=req.importance,
            source_excerpt=req.source_excerpt,
            status=req.status,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "memory": item}


@router.patch("/memory/{memory_id}")
async def update_memory(
    memory_id: int, req: MemoryUpdateRequest, request: Request
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), req.user_id)
    clean_pid = (req.persona_id or "").strip() or None
    updated = rt.memory.update_memory(
        clean_user,
        memory_id,
        persona_id=clean_pid,
        content=req.content,
        category=req.category,
        keywords=req.keywords,
        importance=req.importance,
        status=req.status,
        source_excerpt=req.source_excerpt,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Memory #{memory_id} not found")
    return {"ok": True, "memory": updated}


@router.delete("/memory/{memory_id}")
async def delete_memory(
    memory_id: int,
    request: Request,
    user_id: str = Query(default="owner"),
    persona_id: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    clean_pid = (persona_id or "").strip() or None
    deleted = rt.memory.delete_memory(clean_user, memory_id, persona_id=clean_pid)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Memory #{memory_id} not found")
    return {"ok": True, "deleted": True, "memory_id": memory_id}


@router.post("/memory/recall")
async def recall_memories(req: MemoryRecallRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), req.user_id)
    profile = rt.repo.get_or_create_profile(
        clean_user,
        default_persona_id=rt.config.default_persona_id,
        default_timezone=rt.config.timezone,
    )
    pid = (req.persona_id or "").strip() or str(
        profile.get("active_persona_id") or rt.config.default_persona_id
    )
    recalled = rt.memory.recall_memories(
        clean_user,
        pid,
        req.query,
        top_k=max(1, min(20, int(req.top_k))),
        include_core=True,
        reinforce=False,
    )
    return {"ok": True, "user_id": clean_user, "memories": recalled}
