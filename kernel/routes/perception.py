"""Desktop perception ingestion and snapshot inspection routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from kernel.schemas import DesktopPerceptionRequest

router = APIRouter(prefix="/v1", tags=["perception"])


def _runtime(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return rt


@router.post("/perception/desktop")
async def post_desktop_perception(
    req: DesktopPerceptionRequest,
    request: Request,
    inline_proactive: bool = Query(default=False),
) -> dict[str, Any]:
    """Ingest a lightweight desktop activity/idle heartbeat into in-memory perception."""
    rt = _runtime(request)
    effective_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), req.user_id)
    res = rt.desktop.ingest(
        effective_user,
        persona_id=req.persona_id,
        device_id=req.device_id,
        device_name=req.device_name,
        platform=req.platform,
        process_name=req.process_name,
        window_title=req.window_title,
        idle_seconds=req.idle_seconds,
        status=req.status,
        is_private=req.is_private,
        battery_pct=req.battery_pct,
        charging=req.charging,
        timestamp=req.timestamp,
    )

    sig = res.get("signal")
    proactive_result: dict[str, Any] = {"scheduled": False}
    if isinstance(sig, dict):
        ev_type = str(sig.get("event_type") or "")
        ev_payload = sig.get("payload") if isinstance(sig.get("payload"), dict) else {}
        if inline_proactive:
            proactive_result = await rt.proactive.on_event(
                res["user_id"],
                ev_type,
                ev_payload,
                channel="desktop_probe",
                device_id=req.device_id,
            )
        else:
            rt.tasks.spawn(
                rt.proactive.on_event(
                    res["user_id"],
                    ev_type,
                    ev_payload,
                    channel="desktop_probe",
                    device_id=req.device_id,
                ),
                key=f"proactive_desktop:{res['user_id']}:{ev_type}",
                name=f"proactive_desktop:{res['user_id']}",
            )
            proactive_result = {"scheduled": True, "reason": sig.get("reason")}

    return {
        "ok": True,
        "online": res["online"],
        "redacted": res["redacted"],
        "snapshot": res["snapshot"],
        "summary": res["summary"],
        "signal": sig,
        "proactive": proactive_result,
    }


@router.get("/perception/desktop")
async def get_desktop_perception(
    request: Request,
    user_id: str = Query(default="owner"),
) -> dict[str, Any]:
    """Inspect current in-memory desktop perception snapshot (TTL-aware)."""
    rt = _runtime(request)
    clean_user = rt.auth.resolve_user_id(getattr(request.state, "auth", None), user_id)
    return {"ok": True, "desktop": rt.desktop.get_snapshot(clean_user)}
