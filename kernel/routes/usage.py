"""Token usage, prompt cache hit rate, cost estimation, and background quota stats."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from kernel import time_utils

router = APIRouter(prefix="/v1", tags=["usage"])


def _runtime(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return rt


@router.get("/usage")
async def get_usage(
    request: Request,
    scope: str = Query(default="day"),
    user_id: Optional[str] = Query(default=None),
    date: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    rt = _runtime(request)
    clean_scope = scope.strip().lower()
    if clean_scope not in {"day", "month", "all"}:
        raise HTTPException(status_code=400, detail="scope must be one of: day, month, all")

    auth_ctx = getattr(request.state, "auth", None)
    if auth_ctx is not None and not auth_ctx.allow_user_override:
        target_user: Optional[str] = auth_ctx.user_id
    else:
        target_user = user_id.strip() if user_id and user_id.strip() else None

    date_str = date.strip() if date and date.strip() else None
    stats = rt.usage.get_stats(
        scope=clean_scope,
        user_id=target_user,
        now_date=date_str,
    )
    if target_user:
        user_rec = rt.auth_store.get_user_by_id(target_user)
        tz_name = (
            str(user_rec["timezone"])
            if user_rec is not None and user_rec.get("timezone")
            else rt.config.timezone
        )
        eff_date = date_str or time_utils.local_date_str(tz_name)
        daily = rt.auth_store.get_daily_usage(target_user, eff_date)
        stats["daily_quota"] = {
            **daily,
            "quota": (
                int(user_rec["daily_msg_quota"])
                if user_rec is not None
                else (-1 if (auth_ctx and auth_ctx.allow_user_override) else rt.config.default_daily_msg_quota)
            ),
        }
    return {"ok": True, "usage": stats}
