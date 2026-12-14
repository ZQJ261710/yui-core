"""Unified Bearer Token authentication and WebSocket token redaction."""

from __future__ import annotations

import hmac
import re
from typing import Any, Callable, Mapping, Optional

from fastapi import Header, HTTPException

_SENSITIVE_QUERY_RE = re.compile(r"([?&](?:token|t|access_token)=)[^&#\s]+", re.IGNORECASE)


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
