"""Multi-user authentication, scoped device pairing, password hashing, and quota/RPM guards."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import logging
import math
import re
import secrets
from threading import RLock
import time
from typing import Any, Optional, Sequence

from kernel import time_utils
from kernel.auth import AuthContext, verify_token
from kernel.config import KernelConfig
from kernel.storage.auth_store import AuthStore, InviteInvalidError, UsernameTakenError
from kernel.storage.repositories import KernelRepository

_LOGGER = logging.getLogger(__name__)

# Unambiguous 32-character alphabet (explicitly excludes 0, O, 1, I).
PAIRING_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
_PAIRING_CHAR_SET = frozenset(PAIRING_ALPHABET)
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,48}$")
_ALLOWED_PAIR_SCOPES = frozenset({"perception:write", "chat:all"})
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1


class AuthError(Exception):
    """HTTP-mapped authentication or authorization error (never embeds secrets)."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = detail


class AuthRateLimitError(AuthError):
    """Raised when IP or user sliding-window RPM limit is tripped."""

    def __init__(self, retry_after_sec: int, detail: str = "Rate limit exceeded") -> None:
        super().__init__(429, detail)
        self.retry_after_sec = max(1, int(retry_after_sec))


class AuthQuotaExceededError(AuthError):
    """Raised when a user reaches daily_msg_quota."""

    def __init__(self, used: int, quota: int) -> None:
        super().__init__(
            429,
            f"Daily message quota exceeded ({used}/{quota}). Please try again tomorrow.",
        )
        self.used = used
        self.quota = quota


def hash_password(password: str) -> str:
    """Hash a password using stdlib hashlib.scrypt with random 16-byte salt."""
    if not isinstance(password, str) or len(password) < 8 or len(password) > 128:
        raise ValueError("Password length must be between 8 and 128 characters")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=32 * 1024 * 1024,
        dklen=32,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time password verification against a stored scrypt digest."""
    if not password or not stored_hash or not stored_hash.startswith("scrypt$"):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6:
        return False
    _, n_raw, r_raw, p_raw, salt_hex, digest_hex = parts
    try:
        n = int(n_raw)
        r = int(r_raw)
        p = int(p_raw)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False
    if n < 2 or r < 1 or p < 1 or not salt or not expected:
        return False
    candidate = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=32 * 1024 * 1024,
        dklen=len(expected),
    )
    return hmac.compare_digest(candidate, expected)


def hash_secret(raw_secret: str) -> str:
    """One-way SHA-256 hex digest for tokens and pairing codes."""
    return hashlib.sha256((raw_secret or "").encode("utf-8")).hexdigest()


def generate_device_token() -> str:
    """Generate a high-entropy bearer token for a single device session."""
    return f"yui_{secrets.token_urlsafe(32)}"


def generate_pairing_code(length: int = 8) -> str:
    """Generate an 8-char human-readable pairing code without 0/O/1/I ambiguity."""
    return "".join(secrets.choice(PAIRING_ALPHABET) for _ in range(max(6, int(length))))


def normalize_pairing_code(raw: str) -> str:
    """Normalize user-entered pairing code (strip spaces/hyphens, uppercase)."""
    return "".join((raw or "").strip().replace("-", "").split()).upper()


class SlidingWindowLimiter:
    """Thread-safe in-memory per-key sliding window rate limiter."""

    def __init__(self, max_buckets: int = 4096) -> None:
        self._lock = RLock()
        self._buckets: dict[str, deque[float]] = {}
        self._max_buckets = max(64, int(max_buckets))

    def _prune_key(self, key: str, now_mono: float, window_sec: float) -> deque[float]:
        dq = self._buckets.get(key)
        if dq is None:
            if len(self._buckets) >= self._max_buckets:
                cutoff = now_mono - window_sec
                stale = [
                    k for k, vals in self._buckets.items() if not vals or vals[-1] < cutoff
                ]
                for k in stale:
                    del self._buckets[k]
                if len(self._buckets) >= self._max_buckets:
                    self._buckets.pop(next(iter(self._buckets)))
            dq = deque()
            self._buckets[key] = dq
            return dq
        cutoff = now_mono - window_sec
        while dq and dq[0] <= cutoff:
            dq.popleft()
        return dq

    def is_limited(
        self, key: str, limit: int, window_sec: float = 60.0, *, now_mono: Optional[float] = None
    ) -> tuple[bool, int]:
        if limit <= 0:
            return False, 0
        now_val = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            dq = self._prune_key(key, now_val, window_sec)
            if len(dq) >= limit:
                retry = max(1, int(math.ceil(window_sec - (now_val - dq[0]))))
                return True, retry
            return False, 0

    def record(
        self, key: str, window_sec: float = 60.0, *, now_mono: Optional[float] = None
    ) -> None:
        now_val = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            dq = self._prune_key(key, now_val, window_sec)
            dq.append(now_val)

    def allow_and_record(
        self, key: str, limit: int, window_sec: float = 60.0, *, now_mono: Optional[float] = None
    ) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now_val = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            dq = self._prune_key(key, now_val, window_sec)
            if len(dq) >= limit:
                retry = max(1, int(math.ceil(window_sec - (now_val - dq[0]))))
                return False, retry
            dq.append(now_val)
            return True, 0


class AuthService:
    """Coordinate legacy compatibility, invite registration, device pairing, and quotas."""

    def __init__(
        self,
        config: KernelConfig,
        store: AuthStore,
        repo: KernelRepository,
    ) -> None:
        self._config = config
        self._store = store
        self._repo = repo
        self._pair_fail_limiter = SlidingWindowLimiter()
        self._chat_rpm_limiter = SlidingWindowLimiter()

    def bootstrap(self) -> None:
        self._store.init_schema()
        self._store.ensure_owner_record(
            self._config.default_user_id,
            timezone=self._config.timezone,
            username="owner",
            daily_msg_quota=-1,
        )
        boot_invite = (self._config.bootstrap_invite_code or "").strip()
        if boot_invite and self._store.get_invite_code(boot_invite) is None:
            self._store.create_invite_code(
                boot_invite,
                max_uses=50,
                created_by=self._config.default_user_id,
            )

    def authenticate_bearer(self, token: str) -> Optional[AuthContext]:
        clean = (token or "").strip()
        if not clean:
            return None
        if self._config.auth_mode == "legacy_single" and verify_token(
            clean, self._config.core_token
        ):
            return AuthContext(
                user_id=self._config.default_user_id,
                role="owner",
                scopes=frozenset({"chat:all", "perception:write", "admin:all"}),
                token_id=None,
                auth_method="legacy_token",
                allow_user_override=True,
            )

        rec = self._store.lookup_active_token(
            hash_secret(clean),
            touch_now_iso=time_utils.to_iso_utc(),
        )
        if rec is None:
            return None
        return AuthContext(
            user_id=str(rec["user_id"]),
            role=str(rec.get("role") or "user"),
            scopes=frozenset(rec.get("scopes") or ()),
            token_id=str(rec["token_id"]),
            auth_method="device_token",
            allow_user_override=False,
        )

    def resolve_user_id(
        self, auth_ctx: Optional[AuthContext], requested_user_id: Optional[str] = None
    ) -> str:
        """Bind callers strictly to their authenticated user_id unless legacy_single override applies."""
        if auth_ctx is None:
            return (requested_user_id or "").strip() or self._config.default_user_id
        if auth_ctx.allow_user_override:
            return (requested_user_id or "").strip() or auth_ctx.user_id
        return auth_ctx.user_id

    def register(
        self,
        username: str,
        password: str,
        invite_code: str,
        *,
        timezone: Optional[str] = None,
        device_name: str = "Web Client",
    ) -> dict[str, Any]:
        clean_user = (username or "").strip()
        if not _USERNAME_RE.fullmatch(clean_user):
            raise AuthError(
                400,
                "Username must be 3-48 chars using letters, digits, '_', '-', or '.'",
            )
        try:
            pw_hash = hash_password(password)
        except ValueError as exc:
            raise AuthError(400, str(exc)) from exc

        tz_clean = (timezone or "").strip() or self._config.default_user_timezone
        try:
            time_utils.resolve_timezone(tz_clean)
        except Exception:
            tz_clean = self._config.default_user_timezone

        clean_device = " ".join((device_name or "Web Client").split())[:64] or "Web Client"
        user_id = f"u_{secrets.token_hex(8)}"
        token_id = f"tok_{secrets.token_hex(8)}"
        raw_token = generate_device_token()
        scopes = ["chat:all"]

        try:
            user = self._store.register_user_with_invite(
                user_id=user_id,
                username=clean_user,
                password_hash=pw_hash,
                invite_code=invite_code,
                timezone=tz_clean,
                daily_msg_quota=self._config.default_daily_msg_quota,
                token_id=token_id,
                token_hash=hash_secret(raw_token),
                device_name=clean_device,
                scopes=scopes,
            )
        except InviteInvalidError as exc:
            raise AuthError(400, str(exc)) from exc
        except UsernameTakenError as exc:
            raise AuthError(409, str(exc)) from exc

        self._repo.get_or_create_profile(
            user_id,
            default_persona_id=self._config.default_persona_id,
            default_timezone=tz_clean,
        )
        return {
            "ok": True,
            "user": {
                "user_id": user["user_id"],
                "username": user["username"],
                "timezone": user["timezone"],
                "role": user["role"],
                "daily_msg_quota": user["daily_msg_quota"],
            },
            "token": raw_token,
            "token_id": token_id,
            "scopes": scopes,
            "device_name": clean_device,
        }

    def login(
        self,
        username: str,
        password: str,
        *,
        device_name: str = "Web Client",
    ) -> dict[str, Any]:
        clean_user = (username or "").strip()
        user = self._store.get_user_by_username(clean_user)
        if user is None or user.get("disabled") or not verify_password(
            password, str(user.get("password_hash") or "")
        ):
            raise AuthError(401, "Invalid username or password")

        clean_device = " ".join((device_name or "Web Client").split())[:64] or "Web Client"
        token_id = f"tok_{secrets.token_hex(8)}"
        raw_token = generate_device_token()
        scopes = ["chat:all"]
        self._store.create_device_token(
            token_id=token_id,
            user_id=user["user_id"],
            token_hash=hash_secret(raw_token),
            device_name=clean_device,
            scopes=scopes,
        )
        return {
            "ok": True,
            "user": {
                "user_id": user["user_id"],
                "username": user["username"],
                "timezone": user["timezone"],
                "role": user["role"],
                "daily_msg_quota": user["daily_msg_quota"],
            },
            "token": raw_token,
            "token_id": token_id,
            "scopes": scopes,
            "device_name": clean_device,
        }

    def create_pairing_code(
        self,
        auth_ctx: AuthContext,
        *,
        user_id_override: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        ttl_seconds: int = 180,
    ) -> dict[str, Any]:
        target_user = self.resolve_user_id(auth_ctx, user_id_override)
        # Ensure target user exists in registry (relevant in legacy_single if owner wasn't touched yet)
        if self._store.get_user_by_id(target_user) is None:
            self._store.ensure_owner_record(
                target_user,
                timezone=self._config.timezone,
                username=target_user,
                daily_msg_quota=-1,
            )

        requested = [str(s).strip() for s in (scopes or ["perception:write"]) if str(s).strip()]
        if not requested:
            requested = ["perception:write"]
        invalid = [s for s in requested if s not in _ALLOWED_PAIR_SCOPES]
        if invalid:
            raise AuthError(400, f"Unsupported pairing scope(s): {', '.join(invalid)}")
        if "chat:all" in requested and not auth_ctx.has_any_scope(("chat:all",)):
            raise AuthError(403, "Cannot grant chat:all scope")
        clean_scopes = list(dict.fromkeys(requested))

        ttl = max(30, min(600, int(ttl_seconds)))
        now_dt = time_utils.now_utc()
        expires_dt = now_dt + timedelta(seconds=ttl)
        raw_code = generate_pairing_code(8)
        self._store.create_pairing_code(
            code_hash=hash_secret(raw_code),
            user_id=target_user,
            scopes=clean_scopes,
            expires_at=time_utils.to_iso_utc(expires_dt),
            now_iso=time_utils.to_iso_utc(now_dt),
        )
        return {
            "ok": True,
            "user_id": target_user,
            "code": raw_code,
            "scopes": clean_scopes,
            "expires_at": time_utils.to_iso_utc(expires_dt),
            "ttl_seconds": ttl,
        }

    def exchange_pairing_code(
        self,
        code: str,
        *,
        device_name: str = "Desktop Probe",
        client_ip: str = "unknown",
        now_utc: Optional[datetime] = None,
    ) -> dict[str, Any]:
        ip_key = f"pair_fail:{(client_ip or 'unknown').strip() or 'unknown'}"
        limited, retry_after = self._pair_fail_limiter.is_limited(
            ip_key, self._config.pair_exchange_rpm_limit, 60.0
        )
        if limited:
            raise AuthRateLimitError(
                retry_after,
                "Too many failed pairing attempts; please retry later.",
            )

        clean_code = normalize_pairing_code(code)
        if len(clean_code) != 8 or any(ch not in _PAIRING_CHAR_SET for ch in clean_code):
            self._pair_fail_limiter.record(ip_key, 60.0)
            raise AuthError(400, "Invalid, expired, or already used pairing code")

        clean_device = " ".join((device_name or "Paired Device").split())[:64] or "Paired Device"
        token_id = f"tok_{secrets.token_hex(8)}"
        raw_token = generate_device_token()
        minted = self._store.consume_pairing_code_and_issue_token(
            code_hash=hash_secret(clean_code),
            token_id=token_id,
            token_hash=hash_secret(raw_token),
            device_name=clean_device,
            now_utc=now_utc,
        )
        if minted is None:
            self._pair_fail_limiter.record(ip_key, 60.0)
            raise AuthError(400, "Invalid, expired, or already used pairing code")

        return {
            "ok": True,
            "user_id": minted["user_id"],
            "token": raw_token,
            "token_id": minted["token_id"],
            "device_name": minted["device_name"],
            "scopes": minted["scopes"],
        }

    def list_devices(self, user_id: str) -> list[dict[str, Any]]:
        return self._store.list_device_tokens(user_id)

    def revoke_device(self, user_id: str, token_id: str) -> bool:
        return self._store.revoke_device_token(user_id, token_id)

    def create_invite_code(
        self,
        created_by: str,
        *,
        code: Optional[str] = None,
        max_uses: int = 1,
        expires_in_hours: Optional[float] = None,
    ) -> dict[str, Any]:
        raw_code = (code or "").strip() or f"YUI-{generate_pairing_code(8)}"
        exp_iso = ""
        if expires_in_hours is not None and expires_in_hours > 0:
            exp_dt = time_utils.now_utc() + timedelta(hours=float(expires_in_hours))
            exp_iso = time_utils.to_iso_utc(exp_dt)
        return self._store.create_invite_code(
            raw_code,
            max_uses=max_uses,
            expires_at=exp_iso,
            created_by=created_by,
        )

    def check_chat_rpm(self, user_id: str) -> None:
        limit = int(self._config.chat_rpm_limit)
        if limit <= 0:
            return
        clean_uid = (user_id or "owner").strip() or "owner"
        allowed, retry_after = self._chat_rpm_limiter.allow_and_record(
            f"chat_rpm:{clean_uid}", limit, 60.0
        )
        if not allowed:
            raise AuthRateLimitError(
                retry_after,
                f"Chat rate limit exceeded ({limit}/min). Please slow down.",
            )

    def check_and_consume_chat_quota(
        self, user_id: str, auth_ctx: Optional[AuthContext]
    ) -> tuple[str, int, int]:
        clean_uid = (user_id or "owner").strip() or "owner"
        user = self._store.get_user_by_id(clean_uid)
        tz_name = (
            str(user["timezone"])
            if user is not None and user.get("timezone")
            else self._config.timezone
        )
        date_str = time_utils.local_date_str(tz_name)
        if user is not None:
            quota = int(user["daily_msg_quota"])
        elif auth_ctx is not None and auth_ctx.allow_user_override:
            quota = -1
        else:
            quota = int(self._config.default_daily_msg_quota)

        allowed, used, limit = self._store.consume_daily_quota(
            clean_uid, date_str, quota, now_iso=time_utils.to_iso_utc()
        )
        if not allowed:
            raise AuthQuotaExceededError(used, limit)
        return date_str, used, limit

    def record_chat_tokens(self, user_id: str, date_str: str, est_tokens: int) -> None:
        self._store.add_daily_tokens(user_id, date_str, est_tokens)
