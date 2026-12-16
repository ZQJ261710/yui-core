"""Central SQLite WAL registry store for users, invites, scoped device tokens, pairing codes, and daily usage."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone as _dt_timezone
from pathlib import Path
from threading import RLock
from typing import Any, Optional, Union

from kernel import time_utils

_REGISTRY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    timezone TEXT NOT NULL DEFAULT 'Asia/Shanghai',
    role TEXT NOT NULL DEFAULT 'user',
    daily_msg_quota INTEGER NOT NULL DEFAULT 120,
    disabled INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS invite_codes (
    code TEXT PRIMARY KEY,
    max_uses INTEGER NOT NULL DEFAULT 1,
    used_count INTEGER NOT NULL DEFAULT 0,
    expires_at TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL DEFAULT 'owner'
);

CREATE TABLE IF NOT EXISTS device_tokens (
    token_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    device_name TEXT NOT NULL DEFAULT '',
    scopes TEXT NOT NULL DEFAULT '["chat:all"]',
    last_used_at TEXT NOT NULL DEFAULT '',
    revoked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_device_tokens_user
    ON device_tokens (user_id, revoked, created_at DESC);

CREATE TABLE IF NOT EXISTS pairing_codes (
    code_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    scopes TEXT NOT NULL DEFAULT '["perception:write"]',
    expires_at TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_pairing_user_exp
    ON pairing_codes (user_id, used, expires_at);

CREATE TABLE IF NOT EXISTS usage_daily (
    user_id TEXT NOT NULL,
    date_str TEXT NOT NULL,
    msg_count INTEGER NOT NULL DEFAULT 0,
    est_tokens INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (user_id, date_str)
);
"""


class RegistryError(Exception):
    """Base error for central registry operations."""


class InviteInvalidError(RegistryError):
    """Raised when an invite code is missing, expired, or exhausted."""


class UsernameTakenError(RegistryError):
    """Raised when attempting to register an already taken username."""


def _parse_scopes(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(s).strip() for s in raw if str(s).strip()]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(s).strip() for s in parsed if str(s).strip()]
    except Exception:
        pass
    return []


class AuthStore:
    """Centralized user registry and token metadata store backed by data/registry.db."""

    def __init__(self, db_path: Union[Path, str]) -> None:
        self.db_path = Path(db_path)
        self._lock = RLock()
        self._initialized = False

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA cache_size=-4000")
        return conn

    def init_schema(self, *, force: bool = False) -> None:
        with self._lock:
            if self._initialized and not force:
                return
            with closing(self.connect()) as conn, conn:
                conn.executescript(_REGISTRY_SCHEMA_SQL)
            self._initialized = True

    def ensure_owner_record(
        self,
        owner_user_id: str,
        *,
        timezone: str = "Europe/Madrid",
        username: str = "owner",
        daily_msg_quota: int = -1,
    ) -> dict[str, Any]:
        """Idempotently register the primary owner account without overwriting user settings."""
        self.init_schema()
        clean_uid = (owner_user_id or "owner").strip() or "owner"
        clean_name = (username or clean_uid).strip() or clean_uid
        now_iso = time_utils.to_iso_utc()
        with closing(self.connect()) as conn, conn:
            existing = conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (clean_uid,)
            ).fetchone()
            if existing is None:
                # Ensure unique username if custom username collides
                name_row = conn.execute(
                    "SELECT user_id FROM users WHERE username = ?", (clean_name,)
                ).fetchone()
                if name_row is not None:
                    clean_name = clean_uid
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, username, password_hash, timezone, role,
                        daily_msg_quota, disabled, created_at
                    )
                    VALUES (?, ?, '!disabled', ?, 'owner', ?, 0, ?)
                    """,
                    (clean_uid, clean_name, timezone or "Europe/Madrid", int(daily_msg_quota), now_iso),
                )
                existing = conn.execute(
                    "SELECT * FROM users WHERE user_id = ?", (clean_uid,)
                ).fetchone()
        return self._user_from_row(existing)

    # ------------------------------------------------------------------
    # Invite codes
    # ------------------------------------------------------------------
    def create_invite_code(
        self,
        code: str,
        *,
        max_uses: int = 1,
        expires_at: str = "",
        created_by: str = "owner",
    ) -> dict[str, Any]:
        self.init_schema()
        clean_code = (code or "").strip()
        if not clean_code:
            raise ValueError("Invite code must not be empty")
        with closing(self.connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO invite_codes (code, max_uses, used_count, expires_at, created_by)
                VALUES (?, ?, 0, ?, ?)
                """,
                (clean_code, max(1, int(max_uses)), (expires_at or "").strip(), created_by.strip() or "owner"),
            )
            row = conn.execute(
                "SELECT * FROM invite_codes WHERE code = ?", (clean_code,)
            ).fetchone()
        return dict(row)

    def get_invite_code(self, code: str) -> Optional[dict[str, Any]]:
        self.init_schema()
        clean_code = (code or "").strip()
        if not clean_code:
            return None
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT * FROM invite_codes WHERE code = ?", (clean_code,)
            ).fetchone()
        return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # Users & registration
    # ------------------------------------------------------------------
    def register_user_with_invite(
        self,
        *,
        user_id: str,
        username: str,
        password_hash: str,
        invite_code: str,
        timezone: str,
        daily_msg_quota: int,
        token_id: str,
        token_hash: str,
        device_name: str,
        scopes: list[str],
        now_utc: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Atomically consume an invite code, insert user, and issue initial device_token."""
        self.init_schema()
        ref_now = (
            now_utc.astimezone(_dt_timezone.utc)
            if (now_utc and now_utc.tzinfo)
            else (now_utc.replace(tzinfo=_dt_timezone.utc) if now_utc else time_utils.now_utc())
        )
        now_iso = time_utils.to_iso_utc(ref_now)
        clean_code = (invite_code or "").strip()
        clean_username = (username or "").strip()
        scopes_json = json.dumps(scopes, ensure_ascii=False)

        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            inv = conn.execute(
                "SELECT * FROM invite_codes WHERE code = ?", (clean_code,)
            ).fetchone()
            if inv is None:
                raise InviteInvalidError("Invalid invite code")
            if int(inv["used_count"]) >= int(inv["max_uses"]):
                raise InviteInvalidError("Invite code has reached its usage limit")
            exp_raw = str(inv["expires_at"] or "").strip()
            if exp_raw:
                try:
                    exp_dt = time_utils.parse_iso_utc(exp_raw)
                except ValueError as exc:
                    raise InviteInvalidError("Invalid invite expiration") from exc
                if ref_now > exp_dt:
                    raise InviteInvalidError("Invite code has expired")

            existing_user = conn.execute(
                "SELECT user_id FROM users WHERE username = ?", (clean_username,)
            ).fetchone()
            if existing_user is not None:
                raise UsernameTakenError("Username is already registered")

            conn.execute(
                "UPDATE invite_codes SET used_count = used_count + 1 WHERE code = ?",
                (clean_code,),
            )
            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, password_hash, timezone, role,
                    daily_msg_quota, disabled, created_at
                )
                VALUES (?, ?, ?, ?, 'user', ?, 0, ?)
                """,
                (user_id, clean_username, password_hash, timezone, int(daily_msg_quota), now_iso),
            )
            conn.execute(
                """
                INSERT INTO device_tokens (
                    token_id, user_id, token_hash, device_name, scopes,
                    last_used_at, revoked, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (token_id, user_id, token_hash, device_name, scopes_json, now_iso, now_iso),
            )
            user_row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()

        return self._user_from_row(user_row)

    def get_user_by_username(self, username: str) -> Optional[dict[str, Any]]:
        self.init_schema()
        clean = (username or "").strip()
        if not clean:
            return None
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (clean,)
            ).fetchone()
        return self._user_from_row(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> Optional[dict[str, Any]]:
        self.init_schema()
        clean = (user_id or "").strip()
        if not clean:
            return None
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (clean,)
            ).fetchone()
        return self._user_from_row(row) if row is not None else None

    def update_user_timezone(self, user_id: str, tz_name: str) -> bool:
        self.init_schema()
        clean_uid = (user_id or "").strip()
        clean_tz = (tz_name or "").strip()
        if not clean_uid or not clean_tz:
            return False
        with closing(self.connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE users SET timezone = ? WHERE user_id = ?", (clean_tz, clean_uid)
            )
            return int(cur.rowcount or 0) > 0

    def update_user_quota(self, user_id: str, daily_msg_quota: int) -> bool:
        self.init_schema()
        clean_uid = (user_id or "").strip()
        if not clean_uid:
            return False
        with closing(self.connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE users SET daily_msg_quota = ? WHERE user_id = ?",
                (int(daily_msg_quota), clean_uid),
            )
            return int(cur.rowcount or 0) > 0

    def set_user_disabled(self, user_id: str, disabled: bool) -> bool:
        self.init_schema()
        clean_uid = (user_id or "").strip()
        if not clean_uid:
            return False
        with closing(self.connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE users SET disabled = ? WHERE user_id = ?",
                (1 if disabled else 0, clean_uid),
            )
            return int(cur.rowcount or 0) > 0

    def set_user_password(self, user_id: str, password_hash: str) -> bool:
        self.init_schema()
        clean_uid = (user_id or "").strip()
        if not clean_uid or not password_hash:
            return False
        with closing(self.connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE users SET password_hash = ? WHERE user_id = ?",
                (password_hash, clean_uid),
            )
            return int(cur.rowcount or 0) > 0

    def list_user_ids(self) -> list[str]:
        self.init_schema()
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT user_id FROM users ORDER BY created_at, user_id").fetchall()
        return [str(r["user_id"]) for r in rows]

    @staticmethod
    def _user_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["disabled"] = bool(data.get("disabled", 0))
        data["daily_msg_quota"] = int(data.get("daily_msg_quota", 120))
        return data

    # ------------------------------------------------------------------
    # Scoped device tokens & single-use pairing codes
    # ------------------------------------------------------------------
    def create_device_token(
        self,
        *,
        token_id: str,
        user_id: str,
        token_hash: str,
        device_name: str,
        scopes: list[str],
        now_iso: Optional[str] = None,
    ) -> dict[str, Any]:
        self.init_schema()
        ts = now_iso or time_utils.to_iso_utc()
        scopes_json = json.dumps(scopes, ensure_ascii=False)
        with closing(self.connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO device_tokens (
                    token_id, user_id, token_hash, device_name, scopes,
                    last_used_at, revoked, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (token_id, user_id, token_hash, device_name, scopes_json, ts, ts),
            )
            row = conn.execute(
                """
                SELECT token_id, user_id, device_name, scopes, last_used_at, revoked, created_at
                FROM device_tokens WHERE token_id = ?
                """,
                (token_id,),
            ).fetchone()
        return self._device_from_row(row)

    def lookup_active_token(
        self,
        token_hash: str,
        *,
        touch_now_iso: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        self.init_schema()
        clean_hash = (token_hash or "").strip()
        if not clean_hash:
            return None
        with closing(self.connect()) as conn, conn:
            row = conn.execute(
                """
                SELECT
                    t.token_id,
                    t.user_id,
                    t.device_name,
                    t.scopes,
                    t.last_used_at,
                    t.revoked,
                    t.created_at,
                    u.username,
                    u.timezone,
                    u.role,
                    u.daily_msg_quota,
                    u.disabled
                FROM device_tokens t
                JOIN users u ON u.user_id = t.user_id
                WHERE t.token_hash = ? AND t.revoked = 0 AND u.disabled = 0
                """,
                (clean_hash,),
            ).fetchone()
            if row is None:
                return None
            if touch_now_iso:
                conn.execute(
                    "UPDATE device_tokens SET last_used_at = ? WHERE token_id = ?",
                    (touch_now_iso, row["token_id"]),
                )
        data = self._device_from_row(row)
        data["username"] = str(row["username"])
        data["timezone"] = str(row["timezone"])
        data["role"] = str(row["role"])
        data["daily_msg_quota"] = int(row["daily_msg_quota"])
        return data

    def list_device_tokens(self, user_id: str) -> list[dict[str, Any]]:
        self.init_schema()
        clean_uid = (user_id or "").strip()
        with closing(self.connect()) as conn:
            rows = conn.execute(
                """
                SELECT token_id, user_id, device_name, scopes, last_used_at, revoked, created_at
                FROM device_tokens
                WHERE user_id = ?
                ORDER BY revoked ASC, created_at DESC
                """,
                (clean_uid,),
            ).fetchall()
        return [self._device_from_row(r) for r in rows]

    def revoke_device_token(self, user_id: str, token_id: str) -> bool:
        self.init_schema()
        clean_uid = (user_id or "").strip()
        clean_tid = (token_id or "").strip()
        if not clean_uid or not clean_tid:
            return False
        with closing(self.connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE device_tokens SET revoked = 1 WHERE user_id = ? AND token_id = ? AND revoked = 0",
                (clean_uid, clean_tid),
            )
            return int(cur.rowcount or 0) > 0

    @staticmethod
    def _device_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "token_id": str(row["token_id"]),
            "user_id": str(row["user_id"]),
            "device_name": str(row["device_name"]),
            "scopes": _parse_scopes(row["scopes"]),
            "last_used_at": str(row["last_used_at"]),
            "revoked": bool(row["revoked"]),
            "created_at": str(row["created_at"]),
        }

    def create_pairing_code(
        self,
        *,
        code_hash: str,
        user_id: str,
        scopes: list[str],
        expires_at: str,
        now_iso: Optional[str] = None,
    ) -> None:
        self.init_schema()
        ts = now_iso or time_utils.to_iso_utc()
        scopes_json = json.dumps(scopes, ensure_ascii=False)
        with closing(self.connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO pairing_codes (code_hash, user_id, scopes, expires_at, used, created_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (code_hash, user_id, scopes_json, expires_at, ts),
            )

    def consume_pairing_code_and_issue_token(
        self,
        *,
        code_hash: str,
        token_id: str,
        token_hash: str,
        device_name: str,
        now_utc: Optional[datetime] = None,
    ) -> Optional[dict[str, Any]]:
        """Atomically redeem an unexpired single-use pairing code and mint a device token."""
        self.init_schema()
        ref_now = (
            now_utc.astimezone(_dt_timezone.utc)
            if (now_utc and now_utc.tzinfo)
            else (now_utc.replace(tzinfo=_dt_timezone.utc) if now_utc else time_utils.now_utc())
        )
        now_iso = time_utils.to_iso_utc(ref_now)
        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT p.code_hash, p.user_id, p.scopes, p.expires_at, p.used, u.disabled
                FROM pairing_codes p
                JOIN users u ON u.user_id = p.user_id
                WHERE p.code_hash = ?
                """,
                (code_hash,),
            ).fetchone()
            if row is None or int(row["used"]) != 0 or int(row["disabled"]) != 0:
                return None
            try:
                exp_dt = time_utils.parse_iso_utc(str(row["expires_at"]))
            except ValueError:
                return None
            if ref_now > exp_dt:
                return None

            scopes = _parse_scopes(row["scopes"]) or ["perception:write"]
            scopes_json = json.dumps(scopes, ensure_ascii=False)
            user_id = str(row["user_id"])

            cur = conn.execute(
                "UPDATE pairing_codes SET used = 1 WHERE code_hash = ? AND used = 0",
                (code_hash,),
            )
            if int(cur.rowcount or 0) != 1:
                return None

            conn.execute(
                """
                INSERT INTO device_tokens (
                    token_id, user_id, token_hash, device_name, scopes,
                    last_used_at, revoked, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (token_id, user_id, token_hash, device_name, scopes_json, now_iso, now_iso),
            )
            return {
                "token_id": token_id,
                "user_id": user_id,
                "device_name": device_name,
                "scopes": scopes,
                "created_at": now_iso,
            }

    # ------------------------------------------------------------------
    # Daily usage quota counters
    # ------------------------------------------------------------------
    def consume_daily_quota(
        self,
        user_id: str,
        date_str: str,
        quota: int,
        *,
        now_iso: Optional[str] = None,
    ) -> tuple[bool, int, int]:
        """Atomically check and increment daily message count for (user_id, date_str)."""
        self.init_schema()
        clean_uid = (user_id or "owner").strip() or "owner"
        ts = now_iso or time_utils.to_iso_utc()
        q = int(quota)
        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT msg_count FROM usage_daily WHERE user_id = ? AND date_str = ?",
                (clean_uid, date_str),
            ).fetchone()
            current = int(row["msg_count"]) if row is not None else 0
            if q >= 0 and current >= q:
                return False, current, q
            conn.execute(
                """
                INSERT INTO usage_daily (user_id, date_str, msg_count, est_tokens, updated_at)
                VALUES (?, ?, 1, 0, ?)
                ON CONFLICT(user_id, date_str) DO UPDATE SET
                    msg_count = usage_daily.msg_count + 1,
                    updated_at = excluded.updated_at
                """,
                (clean_uid, date_str, ts),
            )
            return True, current + 1, q

    def add_daily_tokens(
        self,
        user_id: str,
        date_str: str,
        est_tokens: int,
        *,
        now_iso: Optional[str] = None,
    ) -> None:
        self.init_schema()
        tokens = max(0, int(est_tokens))
        if tokens <= 0:
            return
        clean_uid = (user_id or "owner").strip() or "owner"
        ts = now_iso or time_utils.to_iso_utc()
        with closing(self.connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO usage_daily (user_id, date_str, msg_count, est_tokens, updated_at)
                VALUES (?, ?, 0, ?, ?)
                ON CONFLICT(user_id, date_str) DO UPDATE SET
                    est_tokens = usage_daily.est_tokens + excluded.est_tokens,
                    updated_at = excluded.updated_at
                """,
                (clean_uid, date_str, tokens, ts),
            )

    def get_daily_usage(self, user_id: str, date_str: str) -> dict[str, Any]:
        self.init_schema()
        clean_uid = (user_id or "owner").strip() or "owner"
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT msg_count, est_tokens, updated_at FROM usage_daily WHERE user_id = ? AND date_str = ?",
                (clean_uid, date_str),
            ).fetchone()
        if row is None:
            return {"user_id": clean_uid, "date": date_str, "msg_count": 0, "est_tokens": 0}
        return {
            "user_id": clean_uid,
            "date": date_str,
            "msg_count": int(row["msg_count"]),
            "est_tokens": int(row["est_tokens"]),
        }
