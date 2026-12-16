"""Unified Bearer Token authentication, scoped device tokens, and WebSocket token redaction."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import ipaddress
import re
from typing import Any, Callable, Iterable, Mapping, Optional

from fastapi import Header, HTTPException, Request

_SENSITIVE_QUERY_RE = re.compile(r"([?&](?:token|t|access_token)=)[^&#\s]+", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class AuthContext:
    """Resolved authentication principal and hard capability scopes."""

    user_id: str
    role: str
    scopes: frozenset[str]
    token_id: Optional[str] = None
    auth_method: str = "device_token"
    allow_user_override: bool = False

    def has_any_scope(self, required_scopes: Iterable[str]) -> bool:
        if "admin:all" in self.scopes:
            return True
        req = tuple(required_scopes)
        if not req:
            return True
        return any(scope in self.scopes for scope in req)


def verify_token(candidate: Optional[str], expected: str) -> bool:
    """Constant-time token verification that fails closed when expected is blank."""
    expected_clean = (expected or "").strip()
    candidate_clean = (candidate or "").strip()
    if not expected_clean or not candidate_clean:
        return False
    return hmac.compare_digest(
        candidate_clean.encode("utf-8"),
        expected_clean.encode("utf-8"),
    )


def extract_http_bearer(authorization: Optional[str]) -> str:
    """Extract bearer token from an HTTP Authorization header."""
    if not authorization:
        return ""
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return token.strip()


def make_http_auth_dependency(get_expected_token: Callable[[], str]) -> Callable[..., str]:
    """Build a FastAPI dependency enforcing Authorization: Bearer <YUI_CORE_TOKEN>."""

    async def require_bearer_token(
        authorization: Optional[str] = Header(default=None),
    ) -> str:
        token = extract_http_bearer(authorization)
        if not verify_token(token, get_expected_token()):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return token

    return require_bearer_token


def make_scoped_auth_dependency(
    get_auth_service: Callable[[], Any],
    *,
    required_scopes: tuple[str, ...] = ("chat:all",),
    owner_only: bool = False,
) -> Callable[..., Any]:
    """Build a FastAPI dependency validating Bearer token + scopes (401/403) and setting request.state.auth."""

    async def require_scoped_auth(
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> AuthContext:
        auth_svc = get_auth_service()
        if auth_svc is None:
            raise HTTPException(status_code=503, detail="Auth service not initialized")
        token = extract_http_bearer(authorization)
        ctx = auth_svc.authenticate_bearer(token)
        if ctx is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not ctx.has_any_scope(required_scopes):
            raise HTTPException(
                status_code=403,
                detail="Insufficient token scope",
            )
        if owner_only and ctx.role != "owner":
            raise HTTPException(
                status_code=403,
                detail="Owner role required",
            )
        request.state.auth = ctx
        return ctx

    return require_scoped_auth


def extract_ws_handshake_token(
    headers: Mapping[str, str], query_params: Mapping[str, str]
) -> tuple[str, str]:
    """Prefer Authorization: Bearer header; fall back to ?token= / ?t= query compatibility."""
    auth_header = ""
    for key, val in headers.items():
        if key.lower() == "authorization":
            auth_header = val
            break
    bearer = extract_http_bearer(auth_header)
    if bearer:
        return bearer, "header"

    query_token = (query_params.get("token") or query_params.get("t") or "").strip()
    if query_token:
        return query_token, "query"
    return "", "none"


def verify_ws_auth_frame(frame: Mapping[str, Any], expected: str) -> bool:
    """Validate a post-connect WebSocket first-frame auth payload."""
    if not isinstance(frame, Mapping):
        return False
    if frame.get("type") != "auth":
        return False
    token = frame.get("token")
    if not isinstance(token, str):
        return False
    return verify_token(token, expected)


def redact_ws_target(raw_path_or_url: str) -> str:
    """Mask ?token= / ?t= query parameters so tokens never leak to logs."""
    if not raw_path_or_url:
        return ""
    return _SENSITIVE_QUERY_RE.sub(r"\1***", raw_path_or_url)


DEFAULT_TRUSTED_PROXIES: tuple[str, ...] = ("127.0.0.1", "::1")


def _is_trusted_proxy(peer_host: str, trusted_proxies: Iterable[str]) -> bool:
    clean_peer = (peer_host or "").strip()
    if not clean_peer:
        return False
    peer_ip = None
    try:
        peer_ip = ipaddress.ip_address(clean_peer)
    except ValueError:
        peer_ip = None

    for entry in trusted_proxies:
        candidate = (entry or "").strip()
        if not candidate:
            continue
        if clean_peer == candidate:
            return True
        if peer_ip is not None:
            try:
                net = ipaddress.ip_network(candidate, strict=False)
            except ValueError:
                continue
            if peer_ip in net:
                return True
    return False


def get_client_ip(
    request: Request, trusted_proxies: Optional[Iterable[str]] = None
) -> str:
    """Resolve client IP from X-Forwarded-For / X-Real-IP ONLY when peer is a trusted proxy."""
    peer_host = (request.client.host if request.client else "").strip()
    proxies = tuple(trusted_proxies) if trusted_proxies is not None else DEFAULT_TRUSTED_PROXIES
    if _is_trusted_proxy(peer_host, proxies):
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            hop = " ".join(xff.split(",")[0].split()).strip()
            if hop:
                return hop
        x_real = " ".join((request.headers.get("x-real-ip") or "").split()).strip()
        if x_real:
            return x_real
    return peer_host or "unknown"
