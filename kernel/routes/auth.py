"""Authentication, invite registration, scoped device pairing, and token revocation routes."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from kernel.auth import AuthContext
from kernel.schemas import (
    AuthLoginRequest,
    AuthRegisterRequest,
    InviteCreateRequest,
    PairCreateRequest,
    PairExchangeRequest,
)
from kernel.services.auth_service import AuthError, AuthRateLimitError

public_auth_router = APIRouter(prefix="/v1/auth", tags=["auth"])
protected_auth_router = APIRouter(prefix="/v1/auth", tags=["auth"])


def _runtime(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return rt


def _client_ip(request: Request) -> str:
    host = request.client.host if request.client else ""
    if host in {"127.0.0.1", "::1", "localhost", "testclient"}:
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            hop = xff.split(",")[0].strip()
            if hop:
                return hop
    return host or "unknown"


@public_auth_router.post("/register")
async def post_auth_register(req: AuthRegisterRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    try:
        return rt.auth.register(
            req.username,
            req.password,
            req.invite_code,
            timezone=req.timezone,
            device_name=req.device_name,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@public_auth_router.post("/login")
async def post_auth_login(req: AuthLoginRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    try:
        return rt.auth.login(
            req.username,
            req.password,
            device_name=req.device_name,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@public_auth_router.post("/pair/exchange")
async def post_auth_pair_exchange(req: PairExchangeRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    try:
        return rt.auth.exchange_pairing_code(
            req.code,
            device_name=req.device_name,
            client_ip=_client_ip(request),
        )
    except AuthRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=exc.detail,
            headers={"Retry-After": str(exc.retry_after_sec)},
        ) from exc
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@protected_auth_router.post("/pair/create")
async def post_auth_pair_create(req: PairCreateRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    auth_ctx: Optional[AuthContext] = getattr(request.state, "auth", None)
    if auth_ctx is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        return rt.auth.create_pairing_code(
            auth_ctx,
            user_id_override=req.user_id,
            scopes=req.scopes,
            ttl_seconds=req.ttl_seconds,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@protected_auth_router.get("/devices")
async def get_auth_devices(
    request: Request,
    user_id: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    rt = _runtime(request)
    auth_ctx: Optional[AuthContext] = getattr(request.state, "auth", None)
    target_user = rt.auth.resolve_user_id(auth_ctx, user_id)
    return {
        "ok": True,
        "user_id": target_user,
        "devices": rt.auth.list_devices(target_user),
    }


@protected_auth_router.delete("/devices/{token_id}")
async def delete_auth_device(
    token_id: str,
    request: Request,
    user_id: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    rt = _runtime(request)
    auth_ctx: Optional[AuthContext] = getattr(request.state, "auth", None)
    target_user = rt.auth.resolve_user_id(auth_ctx, user_id)
    revoked = rt.auth.revoke_device(target_user, token_id)
    if not revoked:
        raise HTTPException(status_code=404, detail=f"Device token '{token_id}' not found")
    return {"ok": True, "revoked": True, "user_id": target_user, "token_id": token_id}


@protected_auth_router.post("/invites")
async def post_auth_invites(req: InviteCreateRequest, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    auth_ctx: Optional[AuthContext] = getattr(request.state, "auth", None)
    if auth_ctx is None or auth_ctx.role != "owner":
        raise HTTPException(status_code=403, detail="Owner role required")
    try:
        invite = rt.auth.create_invite_code(
            auth_ctx.user_id,
            code=req.code,
            max_uses=req.max_uses,
            expires_in_hours=req.expires_in_hours,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "invite": invite}
