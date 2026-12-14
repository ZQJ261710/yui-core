"""Token usage, prompt cache hit rate, cost estimation, and background quota stats."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request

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
    stats = rt.usage.get_stats(
        scope=clean_scope,
        user_id=user_id.strip() if user_id and user_id.strip() else None,
        now_date=date.strip() if date and date.strip() else None,
    )
    return {"ok": True, "usage": stats}
