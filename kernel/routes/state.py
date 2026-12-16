"""User state, persona management, and chat history inspection routes."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Body, HTTPException, Query, Request

from kernel.schemas import PersonaCreateRequest, PersonaPatchRequest, StatePatchRequest

router = APIRouter(prefix="/v1", tags=["state"])


def _runtime(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return rt


def _build_state_snapshot(rt: Any, user_id: str) -> dict[str, Any]:
    clean_user = (user_id or "owner").strip() or "owner"
    profile = rt.repo.get_or_create_profile(
        clean_user,
        default_persona_id=rt.config.default_persona_id,
        default_timezone=rt.config.timezone,
    )
    persona_id = str(profile.get("active_persona_id") or rt.config.default_persona_id)
    persona = rt.repo.ensure_default_persona(persona_id)
    tz_name = str(profile.get("timezone") or rt.config.timezone)

    return {
        "ok": True,
        "user_id": clean_user,
        "profile": profile,
        "persona": persona,
        "presence": rt.repo.get_presence(clean_user),
        "emotion": rt.emotion.get_state(clean_user, persona_id, tz_name=tz_name),
        "life": rt.life.get_state(clean_user, persona_id),
        "bond": rt.bond.get_bond_summary(clean_user, persona_id),
        "habitat": rt.habitat.sense(clean_user),
        "inner_mind": rt.inner_mind.get_mind_snapshot(clean_user, persona_id),
        "proactive": rt.proactive.get_state_snapshot(clean_user),
        "desktop_perception": (
            rt.desktop.get_snapshot(clean_user)
            if getattr(rt, "desktop", None) is not None
            else None
        ),
        "online_devices": rt.bus.devices.list_online_devices(clean_user),
        "online_ws": rt.bus.list_online_ws(clean_user),
        "tools": rt.tools.list_names(),
        "plugins": {
            "loaded": list(rt.plugin_report.loaded),
            "failed": dict(rt.plugin_report.failed),
            "skipped": list(rt.plugin_report.skipped),
        },
        "background_circuit_breaker": rt.budget.status_snapshot(),
    }


@router.get("/state")
async def get_state(
    request: Request,
    user_id: str = Query(default="owner"),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    return _build_state_snapshot(rt, clean_user)


@router.patch("/state")
async def patch_state(req: StatePatchRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), req.user_id)
    profile = rt.repo.get_or_create_profile(
        clean_user,
        default_persona_id=rt.config.default_persona_id,
        default_timezone=rt.config.timezone,
    )

    updates: dict[str, Any] = {}
    if req.persona_id is not None:
        pid = req.persona_id.strip()
        if rt.repo.get_persona(pid) is None:
            raise HTTPException(status_code=404, detail=f"Persona '{pid}' not found")
        updates["active_persona_id"] = pid
    if req.timezone is not None:
        updates["timezone"] = req.timezone.strip()
    if req.city is not None:
        updates["city"] = req.city.strip()
    if req.sleep_mode is not None:
        updates["sleep_mode"] = req.sleep_mode
    if req.proactive_enabled is not None:
        updates["proactive_enabled"] = req.proactive_enabled
    if req.memory_enabled is not None:
        updates["memory_enabled"] = req.memory_enabled

    if updates:
        profile = rt.repo.update_profile(clean_user, **updates)
        if "timezone" in updates:
            rt.auth_store.update_user_timezone(clean_user, updates["timezone"])

    persona_id = str(profile.get("active_persona_id") or rt.config.default_persona_id)
    if req.reset_emotion:
        rt.emotion.reset_state(clean_user, persona_id)
    if req.reset_life:
        rt.life.clear_state(clean_user, persona_id)

    return _build_state_snapshot(rt, clean_user)


@router.get("/personas")
async def list_personas(request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    rt.repo.ensure_default_persona(rt.config.default_persona_id)
    items = rt.repo.list_personas()
    return {"ok": True, "personas": items}


@router.get("/personas/{persona_id}")
async def get_persona(persona_id: str, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    persona = rt.repo.get_persona(persona_id)
    if persona is None:
        raise HTTPException(status_code=404, detail=f"Persona '{persona_id}' not found")
    return {"ok": True, "persona": persona}


@router.post("/personas")
async def create_persona(req: PersonaCreateRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    auth_ctx = getattr(request.state, "auth", None)
    if auth_ctx is not None and auth_ctx.role != "owner":
        raise HTTPException(status_code=403, detail="Owner role required")
    pid = (req.id or "").strip()
    if not pid:
        raise HTTPException(status_code=400, detail="Persona id must not be empty")
    if not req.system_prompt.strip():
        raise HTTPException(status_code=400, detail="system_prompt must not be empty")
    persona = rt.repo.upsert_persona(
        pid,
        name=req.name,
        system_prompt=req.system_prompt,
        description=req.description,
        life_profile=req.life_profile,
        existence_mode=req.existence_mode,
    )
    return {"ok": True, "persona": persona}


@router.put("/personas/{persona_id}")
@router.patch("/personas/{persona_id}")
async def update_persona(
    persona_id: str, req: PersonaPatchRequest, request: Request
) -> dict[str, Any]:
    rt = _runtime(request)
    auth_ctx = getattr(request.state, "auth", None)
    if auth_ctx is not None and auth_ctx.role != "owner":
        raise HTTPException(status_code=403, detail="Owner role required")
    existing = rt.repo.get_persona(persona_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Persona '{persona_id}' not found")

    next_prompt = (
        req.system_prompt
        if req.system_prompt is not None
        else str(existing.get("system_prompt") or "")
    )
    if not next_prompt.strip():
        raise HTTPException(status_code=400, detail="system_prompt must not be empty")

    updated = rt.repo.upsert_persona(
        persona_id,
        name=req.name if req.name is not None else str(existing.get("name") or persona_id),
        system_prompt=next_prompt,
        description=(
            req.description
            if req.description is not None
            else str(existing.get("description") or "")
        ),
        life_profile=(
            req.life_profile
            if req.life_profile is not None
            else str(existing.get("life_profile") or "")
        ),
        existence_mode=(
            req.existence_mode
            if req.existence_mode is not None
            else str(existing.get("existence_mode") or "digital_ai")
        ),
    )
    return {"ok": True, "persona": updated}


@router.delete("/personas/{persona_id}")
async def delete_persona(persona_id: str, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    auth_ctx = getattr(request.state, "auth", None)
    if auth_ctx is not None and auth_ctx.role != "owner":
        raise HTTPException(status_code=403, detail="Owner role required")
    if persona_id.strip() == rt.config.default_persona_id:
        raise HTTPException(status_code=400, detail="Cannot delete default persona")
    deleted = rt.repo.delete_persona(persona_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Persona '{persona_id}' not found")
    return {"ok": True, "deleted": True, "persona_id": persona_id}


@router.get("/history")
async def get_history(
    request: Request,
    user_id: str = Query(default="owner"),
    limit: int = Query(default=40, ge=1, le=200),
    persona_id: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    messages = rt.repo.get_recent_messages(clean_user, limit=limit, persona_id=persona_id)
    return {"ok": True, "user_id": clean_user, "messages": messages}


@router.post("/history/reset")
async def reset_history_context(
    request: Request,
    user_id: Optional[str] = Query(default=None),
    body: Optional[dict[str, Any]] = Body(default=None),
) -> dict[str, Any]:
    rt = _runtime(request)
    body_user = body.get("user_id") if isinstance(body, dict) else None
    raw_user = str(body_user or user_id or "owner").strip() or "owner"
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), raw_user)
    cutoff_id = rt.repo.reset_context_window(clean_user)
    return {
        "ok": True,
        "user_id": clean_user,
        "context_cutoff_id": cutoff_id,
        "truncated": True,
    }


@router.delete("/history")
async def clear_history(
    request: Request,
    user_id: str = Query(default="owner"),
    mode: str = Query(default="delete"),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    if (mode or "delete").strip().lower() == "truncate":
        cutoff_id = rt.repo.reset_context_window(clean_user)
        return {
            "ok": True,
            "user_id": clean_user,
            "cleared": True,
            "truncated": True,
            "context_cutoff_id": cutoff_id,
        }
    rt.repo.clear_messages(clean_user)
    return {"ok": True, "user_id": clean_user, "cleared": True}
