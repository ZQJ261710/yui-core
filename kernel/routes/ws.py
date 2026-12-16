"""WebSocket event bus, ping/pong keepalive, zombie cleanup, and Layer-2 device RPC."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from kernel import time_utils
from kernel.auth import (
    AuthContext,
    extract_ws_handshake_token,
    redact_ws_target,
)
from kernel.schemas import (
    WsApprovalDecisionFrame,
    WsAuthFrame,
    WsInvokeResultFrame,
    WsRegisterCapabilitiesFrame,
)
from kernel.tools.base import ToolContext

_LOGGER = logging.getLogger(__name__)
router = APIRouter(tags=["ws"])


def _safe_target(ws: WebSocket) -> str:
    return redact_ws_target(str(ws.url))


@router.websocket("/v1/ws")
async def websocket_bus(websocket: WebSocket) -> None:
    rt = getattr(websocket.app.state, "runtime", None)
    if rt is None:
        await websocket.close(code=1013, reason="Runtime unavailable")
        return

    config = rt.config
    safe_url = _safe_target(websocket)

    token, auth_mode = extract_ws_handshake_token(websocket.headers, websocket.query_params)
    auth_ctx: Optional[AuthContext] = None
    if auth_mode in ("header", "query"):
        auth_ctx = rt.auth.authenticate_bearer(token)
        if auth_ctx is None:
            _LOGGER.warning("WS auth failed (%s) on %s", auth_mode, safe_url)
            await websocket.close(code=4401, reason="Invalid bearer token")
            return
        if not auth_ctx.has_any_scope(("chat:all",)):
            _LOGGER.warning("WS scope denied (%s) on %s", auth_mode, safe_url)
            await websocket.close(code=4403, reason="Insufficient token scope")
            return

    await websocket.accept()

    raw_user_id = (websocket.query_params.get("user_id") or config.default_user_id or "owner").strip() or "owner"
    channel = (websocket.query_params.get("channel") or "ws").strip() or "ws"
    device_id = (websocket.query_params.get("device_id") or "").strip()
    raw_topics = (websocket.query_params.get("topics") or "*").strip()
    topics = [t.strip() for t in raw_topics.split(",") if t.strip()] or ["*"]
    initial_auth_frame: WsAuthFrame | None = None

    if auth_mode == "none":
        try:
            raw_frame = await asyncio.wait_for(
                websocket.receive_json(),
                timeout=max(1.0, float(config.ws_auth_timeout_sec)),
            )
        except (TimeoutError, WebSocketDisconnect, Exception):
            _LOGGER.warning("WS auth frame missing/timed out on %s", safe_url)
            with contextlib.suppress(Exception):
                await websocket.send_json({"type": "error", "error": "Authentication required"})
            with contextlib.suppress(Exception):
                await websocket.close(code=4401, reason="Authentication required")
            return

        if not isinstance(raw_frame, dict) or raw_frame.get("type") != "auth":
            _LOGGER.warning("WS first-frame auth rejected on %s", safe_url)
            with contextlib.suppress(Exception):
                await websocket.send_json({"type": "error", "error": "Invalid auth token"})
            with contextlib.suppress(Exception):
                await websocket.close(code=4401, reason="Invalid auth token")
            return

        frame_token = raw_frame.get("token")
        auth_ctx = rt.auth.authenticate_bearer(frame_token if isinstance(frame_token, str) else "")
        if auth_ctx is None:
            _LOGGER.warning("WS first-frame auth rejected on %s", safe_url)
            with contextlib.suppress(Exception):
                await websocket.send_json({"type": "error", "error": "Invalid auth token"})
            with contextlib.suppress(Exception):
                await websocket.close(code=4401, reason="Invalid auth token")
            return
        if not auth_ctx.has_any_scope(("chat:all",)):
            _LOGGER.warning("WS first-frame scope denied on %s", safe_url)
            with contextlib.suppress(Exception):
                await websocket.send_json({"type": "error", "error": "Insufficient token scope"})
            with contextlib.suppress(Exception):
                await websocket.close(code=4403, reason="Insufficient token scope")
            return

        initial_auth_frame = WsAuthFrame.model_validate(raw_frame)
        raw_user_id = (initial_auth_frame.user_id or raw_user_id).strip() or "owner"
        channel = (initial_auth_frame.channel or channel).strip() or "ws"
        device_id = (initial_auth_frame.device_id or device_id).strip()
        if initial_auth_frame.topics:
            topics = list(initial_auth_frame.topics)
        auth_mode = "first_frame"

    user_id = rt.auth.resolve_user_id(auth_ctx, raw_user_id)

    rt.repo.get_or_create_profile(
        user_id,
        default_persona_id=config.default_persona_id,
        default_timezone=config.timezone,
    )
    conn = rt.bus.connect_ws(
        user_id,
        channel=channel,
        device_id=device_id,
        topics=topics,
    )
    send_lock = asyncio.Lock()
    last_rx = time.monotonic()

    async def _send(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    try:
        await _send(
            {
                "type": "auth_ok",
                "conn_id": conn.conn_id,
                "user_id": conn.user_id,
                "channel": conn.channel,
                "device_id": conn.device_id,
                "topics": sorted(conn.topics),
                "auth_mode": auth_mode,
                "heartbeat_interval_sec": config.ws_heartbeat_interval_sec,
            }
        )

        if (
            initial_auth_frame is not None
            and initial_auth_frame.device_id.strip()
            and initial_auth_frame.capabilities
        ):
            rec = rt.bus.devices.register_capabilities(
                conn.conn_id,
                conn.user_id,
                initial_auth_frame.device_id.strip(),
                initial_auth_frame.capabilities,
                device_name=initial_auth_frame.device_name,
                device_type=initial_auth_frame.device_type,
                platform=initial_auth_frame.platform,
            )
            await _send(
                {
                    "type": "capabilities_registered",
                    "device_id": rec["device_id"],
                    "capability_count": len(rec["capabilities"]),
                }
            )

        hb_interval = max(1.0, float(config.ws_heartbeat_interval_sec))
        idle_timeout = max(hb_interval * 1.5, float(config.ws_idle_timeout_sec))

        async def _writer() -> None:
            while True:
                try:
                    item = await asyncio.wait_for(conn.queue.get(), timeout=hb_interval)
                except TimeoutError:
                    idle_elapsed = time.monotonic() - last_rx
                    if idle_elapsed > idle_timeout:
                        _LOGGER.info(
                            "Closing idle WS conn=%s user=%s after %.1fs (%s)",
                            conn.conn_id,
                            conn.user_id,
                            idle_elapsed,
                            safe_url,
                        )
                        with contextlib.suppress(Exception):
                            await websocket.close(code=4408, reason="Idle heartbeat timeout")
                        break
                    await _send({"type": "ping", "ts": time_utils.to_iso_utc()})
                    continue

                if item is None:
                    with contextlib.suppress(Exception):
                        await websocket.close(code=1001, reason="Server closing")
                    break
                await _send(item)

        async def _reader() -> None:
            nonlocal last_rx
            while True:
                msg = await websocket.receive_json()
                last_rx = time.monotonic()
                if not isinstance(msg, dict):
                    continue
                msg_type = str(msg.get("type") or "").strip()

                if msg_type == "ping":
                    await _send({"type": "pong", "ts": time_utils.to_iso_utc()})
                elif msg_type == "pong":
                    continue
                elif msg_type == "register_capabilities":
                    frame = WsRegisterCapabilitiesFrame.model_validate(msg)
                    rec = rt.bus.devices.register_capabilities(
                        conn.conn_id,
                        conn.user_id,
                        frame.device_id,
                        frame.capabilities,
                        device_name=frame.device_name,
                        device_type=frame.device_type,
                        platform=frame.platform,
                    )
                    await _send(
                        {
                            "type": "capabilities_registered",
                            "device_id": rec["device_id"],
                            "capability_count": len(rec["capabilities"]),
                        }
                    )
                elif msg_type == "invoke_result":
                    frame = WsInvokeResultFrame.model_validate(msg)
                    rt.bus.devices.resolve_invoke_result(
                        conn.conn_id,
                        frame.request_id,
                        ok=frame.ok,
                        result=frame.result,
                        error=frame.error,
                    )
                elif msg_type == "approval_decision":
                    frame = WsApprovalDecisionFrame.model_validate(msg)
                    profile = rt.repo.get_or_create_profile(
                        conn.user_id,
                        default_persona_id=config.default_persona_id,
                        default_timezone=config.timezone,
                    )
                    ctx = ToolContext(
                        user_id=conn.user_id,
                        channel=conn.channel,
                        persona_id=str(profile.get("active_persona_id") or config.default_persona_id),
                        repo=rt.repo,
                        bus=rt.bus,
                        config=config,
                    )
                    res = await rt.tools.resolve_approval(
                        frame.approval_id, frame.approve, ctx
                    )
                    await _send({"type": "approval_resolved", "result": res})
                elif msg_type == "subscribe":
                    raw = msg.get("topics")
                    if isinstance(raw, list):
                        clean_topics = {
                            str(t).strip() for t in raw if isinstance(t, str) and t.strip()
                        }
                        if clean_topics:
                            conn.topics = clean_topics
                            await _send({"type": "subscribed", "topics": sorted(conn.topics)})
                else:
                    await _send({"type": "error", "error": f"Unknown WS frame type: {msg_type}"})

        writer_task = asyncio.create_task(_writer(), name=f"ws_writer:{conn.conn_id}")
        reader_task = asyncio.create_task(_reader(), name=f"ws_reader:{conn.conn_id}")
        try:
            done, pending = await asyncio.wait(
                {writer_task, reader_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    _LOGGER.debug("WS loop ended conn=%s: %s", conn.conn_id, exc)
        except WebSocketDisconnect:
            pass
    except WebSocketDisconnect:
        pass
    finally:
        rt.bus.disconnect_ws(conn.conn_id)
