"""Chat, SSE streaming, event ingestion, and tool approval routes."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from kernel.schemas import ApprovalDecisionRequest, ChatRequest, ChatResponse, EventRequest
from kernel.services.auth_service import AuthQuotaExceededError, AuthRateLimitError
from kernel.tools.base import ToolContext

router = APIRouter(prefix="/v1", tags=["chat"])


def _runtime(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return rt


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat", response_model=ChatResponse)
async def post_chat(req: ChatRequest, request: Request) -> Any:
    rt = _runtime(request)
    auth_ctx = getattr(request.state, "auth", None)
    effective_user = rt.auth.resolve_user_id(auth_ctx, req.user_id)
    bound_req = req.model_copy(update={"user_id": effective_user})

    try:
        rt.auth.check_chat_rpm(effective_user)
        date_str, _, _ = rt.auth.check_and_consume_chat_quota(effective_user, auth_ctx)
    except AuthRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=exc.detail,
            headers={"Retry-After": str(exc.retry_after_sec)},
        ) from exc
    except AuthQuotaExceededError as exc:
        raise HTTPException(status_code=429, detail=exc.detail) from exc

    if not bound_req.stream:
        resp = await rt.chat.handle_chat(bound_req)
        est_tokens = int((resp.usage or {}).get("total_tokens") or 0)
        if est_tokens > 0:
            rt.auth.record_chat_tokens(effective_user, date_str, est_tokens)
        return resp

    async def _stream_events() -> AsyncIterator[str]:
        try:
            async for chunk in rt.chat.handle_chat_stream(bound_req):
                ev = str(chunk.get("event") or "delta")
                data = chunk.get("data") if isinstance(chunk.get("data"), dict) else {}
                if ev == "done":
                    est_tokens = int((data.get("usage") or {}).get("total_tokens") or 0)
                    if est_tokens > 0:
                        rt.auth.record_chat_tokens(effective_user, date_str, est_tokens)
                yield _format_sse(ev, data)
        except Exception as exc:
            yield _format_sse("error", {"ok": False, "error": str(exc)})

    return StreamingResponse(
        _stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/events")
async def post_events(
    req: EventRequest,
    request: Request,
    inline_proactive: bool = Query(default=False),
) -> dict[str, Any]:
    rt = _runtime(request)
    effective_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), req.user_id)
    bound_req = req.model_copy(update={"user_id": effective_user})
    return await rt.chat.handle_event(bound_req, trigger_proactive_inline=inline_proactive)


@router.post("/approvals/{approval_id}")
async def post_approval_decision(
    approval_id: int,
    req: ApprovalDecisionRequest,
    request: Request,
) -> dict[str, Any]:
    rt = _runtime(request)
    user_id = rt.auth.resolve_user_id(getattr(request.state, "auth", None), req.user_id)
    existing = rt.repo.get_approval(user_id, approval_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Approval #{approval_id} not found")

    profile = rt.repo.get_or_create_profile(
        user_id,
        default_persona_id=rt.config.default_persona_id,
        default_timezone=rt.config.timezone,
    )
    ctx = ToolContext(
        user_id=user_id,
        channel=(req.channel or "web").strip() or "web",
        persona_id=str(profile.get("active_persona_id") or rt.config.default_persona_id),
        repo=rt.repo,
        bus=rt.bus,
        config=rt.config,
    )
    res = await rt.tools.resolve_approval(approval_id, req.approve, ctx)
    if not res.get("ok") and res.get("status") == "not_found":
        raise HTTPException(status_code=404, detail=f"Approval #{approval_id} not found")
    return res
