"""Per-user reminder CRUD routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from kernel import time_utils
from kernel.schemas import ReminderCreateRequest
from kernel.tools.builtin import _parse_due_at

router = APIRouter(prefix="/v1", tags=["reminders"])


def _runtime(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return rt


@router.get("/reminders")
async def list_reminders(
    request: Request,
    user_id: str = Query(default="owner"),
    status: str = Query(default="pending"),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    items = rt.reminders.list_reminders(clean_user, status=status, limit=limit)
    return {"ok": True, "user_id": clean_user, "reminders": items}


@router.post("/reminders")
async def create_reminder(req: ReminderCreateRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), req.user_id)
    profile = rt.repo.get_or_create_profile(
        clean_user,
        default_persona_id=rt.config.default_persona_id,
        default_timezone=rt.config.timezone,
    )
    tz_name = str(profile.get("timezone") or rt.config.timezone)
    now_local = time_utils.now_in_tz(tz_name)
    try:
        due_dt = _parse_due_at(req.due_at, req.delay_minutes, now=now_local)
        row = rt.reminders.create_reminder(
            clean_user,
            title=req.title,
            due_at=due_dt.strftime("%Y-%m-%d %H:%M:%S"),
            repeat_rule=req.repeat_rule,
            note=req.note,
            channel=req.channel or "all",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "reminder": row}


@router.post("/reminders/{reminder_id}/cancel")
async def cancel_reminder(
    reminder_id: int,
    request: Request,
    user_id: str = Query(default="owner"),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    row = rt.reminders.cancel_reminder(clean_user, reminder_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Reminder #{reminder_id} not found")
    return {"ok": True, "reminder": row}


@router.delete("/reminders/{reminder_id}")
async def delete_reminder(
    reminder_id: int,
    request: Request,
    user_id: str = Query(default="owner"),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    deleted = rt.reminders.delete_reminder(clean_user, reminder_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Reminder #{reminder_id} not found")
    return {"ok": True, "deleted": True, "reminder_id": reminder_id}
