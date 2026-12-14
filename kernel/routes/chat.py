"""Chat, SSE streaming, event ingestion, and tool approval routes."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from kernel.schemas import ApprovalDecisionRequest, ChatRequest, ChatResponse, EventRequest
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
    if not req.stream:
        return await rt.chat.handle_chat(req)

    async def _stream_events() -> AsyncIterator[str]:
        try:
            async for chunk in rt.chat.handle_chat_stream(req):
                ev = str(chunk.get("event") or "delta")
                data = chunk.get("data") if isinstance(chunk.get("data"), dict) else {}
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
    return await rt.chat.handle_event(req, trigger_proactive_inline=inline_proactive)


@router.post("/approvals/{approval_id}")
async def post_approval_decision(
    approval_id: int,
    req: ApprovalDecisionRequest,
    request: Request,
) -> dict[str, Any]:
    rt = _runtime(request)
    user_id = (req.user_id or "owner").strip() or "owner"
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
