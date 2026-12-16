"""User-isolated data access repositories over KernelDatabase."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from typing import Any, Optional

from kernel import time_utils
from kernel.storage.database import KernelDatabase

_LOGGER = logging.getLogger(__name__)
_TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"
_REPEAT_RULES = ("none", "daily", "weekdays", "weekly")
_DEFAULT_PERSONA_PROMPT = (
    "你是 Yui，温柔、敏锐、懂事又略带俏皮的数字陪伴伙伴。"
    "用自然口语陪伴用户，记住他在意的小事，真诚回应他的情绪。"
)
_FTS_STOP_TRIGRAMS = frozenset(
    {
        "的时候",
        "是不是",
        "有没有",
        "怎么样",
        "为什么",
        "什么的",
        "可以吗",
        "帮我查",
        "告诉我",
        "我觉得",
        "不知道",
    }
)
_LIKE_STOP_BIGRAMS = frozenset(
    {
        "什么",
        "怎么",
        "可以",
        "没有",
        "不是",
        "这个",
        "那个",
        "一下",
        "还是",
        "因为",
        "所以",
        "如果",
        "但是",
        "就是",
        "已经",
        "或者",
        "时候",
    }
)


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _append_unique(
    target: list[str],
    seen: set[str],
    value: str,
    *,
    limit: int,
) -> None:
    if not value or value in seen or len(target) >= limit:
        return
    seen.add(value)
    target.append(value)


def _clean_optional_persona(persona_id: Optional[str]) -> Optional[str]:
    if persona_id is None:
        return None
    clean = str(persona_id).strip()
    return clean or None


def _clean_persona(persona_id: Optional[str]) -> str:
    return _clean_optional_persona(persona_id) or "default"


def _interleave_tail_head(items: list[str]) -> list[str]:
    left = 0
    right = len(items) - 1
    ordered: list[str] = []
    while left <= right:
        ordered.append(items[right])
        if left != right:
            ordered.append(items[left])
        left += 1
        right -= 1
    return ordered


def build_fts5_trigram_query(
    query: str, *, max_terms: int = 24
) -> tuple[str, list[str], list[str]]:
    """Build an escaped FTS5 trigram MATCH expression plus short-term LIKE fallbacks."""
    q = (query or "").strip()
    if not q:
        return ("", [], [])

    fts_terms: list[str] = []
    fts_seen: set[str] = set()
    explicit_short_terms: list[str] = []
    short_seen: set[str] = set()
    cjk_fallback_bigrams: list[str] = []
    bigram_seen: set[str] = set()

    for word in re.findall(r"[a-z0-9\u00c0-\u024f_+#]+", q.lower()):
        if len(word) >= 3:
            _append_unique(fts_terms, fts_seen, word, limit=max_terms)
        elif len(word) == 2:
            _append_unique(explicit_short_terms, short_seen, word, limit=10)

    for seg in re.findall(r"[\u4e00-\u9fff]+", q):
        seg_len = len(seg)
        if 1 <= seg_len <= 2:
            _append_unique(explicit_short_terms, short_seen, seg, limit=10)
        elif seg_len == 3:
            _append_unique(fts_terms, fts_seen, seg, limit=max_terms)
        else:
            if seg_len <= 6:
                _append_unique(fts_terms, fts_seen, seg, limit=max_terms)
            raw_tris = [
                seg[i : i + 3]
                for i in range(seg_len - 2)
                if seg[i : i + 3] not in _FTS_STOP_TRIGRAMS
            ]
            for tri in _interleave_tail_head(raw_tris):
                _append_unique(fts_terms, fts_seen, tri, limit=max_terms)
            raw_bis = [
                seg[i : i + 2]
                for i in range(seg_len - 1)
                if seg[i : i + 2] not in _LIKE_STOP_BIGRAMS
            ]
            for bi in _interleave_tail_head(raw_bis):
                _append_unique(cjk_fallback_bigrams, bigram_seen, bi, limit=16)

    fts_match_expr = (
        " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in fts_terms)
        if fts_terms
        else ""
    )
    return (fts_match_expr, explicit_short_terms, cjk_fallback_bigrams)


def _loads_json(raw: Any, default: Any) -> Any:
    if isinstance(raw, type(default)):
        return raw
    if not raw or not isinstance(raw, str):
        return default
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, type(default)) else default
    except Exception:
        return default


def _dumps_json(value: Any, fallback: str = "{}") -> str:
    if value is None:
        return fallback
    return json.dumps(value, ensure_ascii=False)


def _advance_repeat_due(current_due: datetime, repeat_rule: str, now: datetime) -> datetime:
    interval = timedelta(days=7 if repeat_rule == "weekly" else 1)
    due = current_due + interval
    while due <= now or (repeat_rule == "weekdays" and due.weekday() >= 5):
        due += interval
    return due


class KernelRepository:
    """Strictly user_id-scoped persistence operations for the v2 kernel."""

    def __init__(self, db: Any) -> None:
        self._db = db

    def ensure_ready(self, user_id: Optional[str] = None) -> None:
        self._db.init_schema(user_id=user_id)

    # ------------------------------------------------------------------
    # Personas
    # ------------------------------------------------------------------
    def upsert_persona(
        self,
        persona_id: str,
        *,
        name: str,
        system_prompt: str,
        description: str = "",
        life_profile: str = "",
        existence_mode: str = "digital_ai",
    ) -> dict[str, Any]:
        self.ensure_ready()
        now = time_utils.to_iso_utc()
        mode = existence_mode if existence_mode in {"digital_ai", "human_companion"} else "digital_ai"
        with closing(self._db.connect()) as conn, conn:
            row = conn.execute(
                """
                INSERT INTO personas (
                    id, name, description, system_prompt, life_profile,
                    existence_mode, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    system_prompt = excluded.system_prompt,
                    life_profile = excluded.life_profile,
                    existence_mode = excluded.existence_mode,
                    updated_at = excluded.updated_at
                RETURNING *
                """,
                (
                    persona_id.strip(),
                    name.strip() or persona_id.strip(),
                    description,
                    system_prompt,
                    life_profile,
                    mode,
                    now,
                    now,
                ),
            ).fetchone()
        return dict(row)

    def get_persona(self, persona_id: str) -> Optional[dict[str, Any]]:
        self.ensure_ready()
        with closing(self._db.connect()) as conn:
            row = conn.execute(
                "SELECT * FROM personas WHERE id = ?", (persona_id.strip(),)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_personas(self) -> list[dict[str, Any]]:
        self.ensure_ready()
        with closing(self._db.connect()) as conn:
            rows = conn.execute("SELECT * FROM personas ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def delete_persona(self, persona_id: str) -> bool:
        self.ensure_ready()
        with closing(self._db.connect()) as conn, conn:
            cur = conn.execute("DELETE FROM personas WHERE id = ?", (persona_id.strip(),))
            return cur.rowcount > 0

    def ensure_default_persona(self, persona_id: str = "persona_e6ed39b6") -> dict[str, Any]:
        existing = self.get_persona(persona_id)
        if existing is not None:
            return existing
        return self.upsert_persona(
            persona_id,
            name="Yui",
            description="Default headless digital companion persona",
            system_prompt=_DEFAULT_PERSONA_PROMPT,
            existence_mode="digital_ai",
        )

    # ------------------------------------------------------------------
    # User Profiles
    # ------------------------------------------------------------------
    def get_or_create_profile(
        self,
        user_id: str,
        *,
        default_persona_id: str = "persona_e6ed39b6",
        default_timezone: str = "Europe/Madrid",
    ) -> dict[str, Any]:
        clean_user = (user_id or "").strip() or "owner"
        self.ensure_ready(clean_user)
        now = time_utils.to_iso_utc()
        with closing(self._db.connect(clean_user)) as conn, conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO user_profiles (
                    user_id, active_persona_id, timezone, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_user, default_persona_id, default_timezone, now, now),
            )
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE user_id = ?", (clean_user,)
            ).fetchone()
        return self._profile_from_row(row)

    def update_profile(self, user_id: str, **fields: Any) -> dict[str, Any]:
        profile = self.get_or_create_profile(user_id)
        clean_user = profile["user_id"]
        allowed = {
            "active_persona_id",
            "timezone",
            "city",
            "sleep_mode",
            "proactive_enabled",
            "memory_enabled",
            "settings_json",
        }
        updates: dict[str, Any] = {}
        for key, val in fields.items():
            if key == "settings" and isinstance(val, dict):
                merged = {**profile["settings"], **val}
                updates["settings_json"] = _dumps_json(merged)
                continue
            if key not in allowed or val is None:
                continue
            if key in {"sleep_mode", "proactive_enabled", "memory_enabled"}:
                updates[key] = int(bool(val))
            elif key == "settings_json" and isinstance(val, dict):
                updates[key] = _dumps_json(val)
            else:
                updates[key] = str(val).strip()

        if not updates:
            return profile

        updates["updated_at"] = time_utils.to_iso_utc()
        assignments = ", ".join(f"{col} = ?" for col in updates)
        with closing(self._db.connect(clean_user)) as conn, conn:
            conn.execute(
                f"UPDATE user_profiles SET {assignments} WHERE user_id = ?",
                (*updates.values(), clean_user),
            )
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE user_id = ?", (clean_user,)
            ).fetchone()
        return self._profile_from_row(row)

    def list_profiles(self) -> list[dict[str, Any]]:
        self.ensure_ready()
        seen: dict[str, dict[str, Any]] = {}
        for conn in self._db.iter_connections():
            with closing(conn):
                rows = conn.execute("SELECT * FROM user_profiles ORDER BY user_id").fetchall()
                for r in rows:
                    item = self._profile_from_row(r)
                    seen.setdefault(item["user_id"], item)
        return [seen[k] for k in sorted(seen.keys())]

    @staticmethod
    def _profile_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["sleep_mode"] = bool(data["sleep_mode"])
        data["proactive_enabled"] = bool(data["proactive_enabled"])
        data["memory_enabled"] = bool(data["memory_enabled"])
        data["settings"] = _loads_json(data.pop("settings_json", "{}"), {})
        return data

    # ------------------------------------------------------------------
    # User Presence
    # ------------------------------------------------------------------
    def get_presence(self, user_id: str) -> dict[str, Any]:
        clean_user = (user_id or "").strip() or "owner"
        self.ensure_ready(clean_user)
        now = time_utils.to_iso_utc()
        with closing(self._db.connect(clean_user)) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO user_presence (user_id, status, updated_at) VALUES (?, 'AWAY', ?)",
                (clean_user, now),
            )
            row = conn.execute(
                "SELECT * FROM user_presence WHERE user_id = ?", (clean_user,)
            ).fetchone()
        return dict(row)

    def set_active(self, user_id: str, timestamp: Optional[str] = None) -> dict[str, Any]:
        ts = time_utils.to_iso_utc(time_utils.parse_iso_utc(timestamp)) if timestamp else time_utils.to_iso_utc()
        self.get_presence(user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            row = conn.execute(
                """
                UPDATE user_presence
                SET status = 'AT_PC', last_active_at = ?, updated_at = ?
                WHERE user_id = ?
                RETURNING *
                """,
                (ts, ts, user_id),
            ).fetchone()
        return dict(row)

    def set_away(self, user_id: str, timestamp: Optional[str] = None) -> dict[str, Any]:
        ts = time_utils.to_iso_utc(time_utils.parse_iso_utc(timestamp)) if timestamp else time_utils.to_iso_utc()
        self.get_presence(user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            row = conn.execute(
                """
                UPDATE user_presence
                SET status = 'AWAY', last_left_at = ?, updated_at = ?
                WHERE user_id = ?
                RETURNING *
                """,
                (ts, ts, user_id),
            ).fetchone()
        return dict(row)

    def set_greeted(self, user_id: str, timestamp: Optional[str] = None) -> dict[str, Any]:
        ts = time_utils.to_iso_utc(time_utils.parse_iso_utc(timestamp)) if timestamp else time_utils.to_iso_utc()
        self.get_presence(user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            row = conn.execute(
                """
                UPDATE user_presence
                SET last_greeted_at = ?, updated_at = ?
                WHERE user_id = ?
                RETURNING *
                """,
                (ts, ts, user_id),
            ).fetchone()
        return dict(row)

    # ------------------------------------------------------------------
    # Chat Messages (shared across channels for same user_id)
    # ------------------------------------------------------------------
    def add_message(
        self,
        *,
        user_id: str,
        persona_id: str,
        channel: str,
        role: str,
        content: str,
        action: str = "",
        meta: Optional[dict[str, Any]] = None,
        created_at: Optional[str] = None,
    ) -> dict[str, Any]:
        self.ensure_ready(user_id)
        ts = created_at or time_utils.to_iso_utc()
        meta_dict = meta if isinstance(meta, dict) else {}
        meta_json = _dumps_json(meta_dict)
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    user_id, persona_id, channel, role, content, action, meta_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, persona_id, channel, role, content, action, meta_json, ts),
            )
            row = conn.execute(
                "SELECT * FROM chat_messages WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return self._chat_from_row(row)

    def get_recent_messages(
        self,
        user_id: str,
        *,
        limit: int = 30,
        persona_id: Optional[str] = None,
        after_id: int = 0,
    ) -> list[dict[str, Any]]:
        self.ensure_ready(user_id)
        safe_limit = max(1, min(500, int(limit)))
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        if int(after_id) > 0:
            clauses.append("id > ?")
            params.append(int(after_id))
        if persona_id:
            clauses.append("persona_id = ?")
            params.append(persona_id)
        params.append(safe_limit)
        with closing(self._db.connect(user_id)) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM chat_messages
                WHERE {' AND '.join(clauses)}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._chat_from_row(r) for r in reversed(rows)]

    def get_latest_message_id(self, user_id: str) -> int:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS max_id FROM chat_messages WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return int(row["max_id"]) if row else 0

    def reset_context_window(self, user_id: str) -> int:
        """Advance user's active conversation cutoff to the latest message id without deleting history."""
        cutoff_id = self.get_latest_message_id(user_id)
        self.update_profile(user_id, settings={"context_cutoff_id": cutoff_id})
        return cutoff_id

    def get_messages_after(
        self, user_id: str, after_id: int, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        self.ensure_ready(user_id)
        safe_limit = max(1, min(500, int(limit)))
        with closing(self._db.connect(user_id)) as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE user_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (user_id, int(after_id), safe_limit),
            ).fetchall()
        return [self._chat_from_row(r) for r in rows]

    def count_messages_after(self, user_id: str, after_id: int) -> int:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chat_messages WHERE user_id = ? AND id > ?",
                (user_id, int(after_id)),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def clear_messages(self, user_id: str) -> int:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
            deleted = int(cur.rowcount or 0)
        self.update_profile(user_id, settings={"context_cutoff_id": 0})
        return deleted

    @staticmethod
    def _chat_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["meta"] = _loads_json(data.pop("meta_json", "{}"), {})
        return data

    # ------------------------------------------------------------------
    # Long-term & Short-term Memories (user_id isolated, cross-channel)
    # ------------------------------------------------------------------
    def list_memories(
        self,
        user_id: str,
        *,
        persona_id: Optional[str] = None,
        status: str = "all",
        category: str = "all",
    ) -> list[dict[str, Any]]:
        self.ensure_ready(user_id)
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        clean_pid = _clean_optional_persona(persona_id)
        if clean_pid:
            clauses.append("persona_id = ?")
            params.append(clean_pid)
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if category and category != "all":
            clauses.append("category = ?")
            params.append(category)
        with closing(self._db.connect(user_id)) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM long_term_memories
                WHERE {' AND '.join(clauses)}
                ORDER BY CASE status WHEN 'pinned' THEN 0 WHEN 'active' THEN 1 ELSE 2 END, id DESC
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_memory(
        self,
        user_id: str,
        memory_id: int,
        *,
        persona_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        self.ensure_ready(user_id)
        clauses = ["user_id = ?", "id = ?"]
        params: list[Any] = [user_id, int(memory_id)]
        clean_pid = _clean_optional_persona(persona_id)
        if clean_pid:
            clauses.append("persona_id = ?")
            params.append(clean_pid)
        with closing(self._db.connect(user_id)) as conn:
            row = conn.execute(
                f"SELECT * FROM long_term_memories WHERE {' AND '.join(clauses)}",
                params,
            ).fetchone()
        return dict(row) if row is not None else None

    def create_memory(
        self,
        user_id: str,
        persona_id: str = "default",
        *,
        content: str,
        category: str = "fact",
        source_excerpt: str = "",
        keywords: str = "",
        importance: float = 0.6,
        strength: float = 1.0,
        status: str = "active",
        timestamp: Optional[str] = None,
    ) -> dict[str, Any]:
        self.ensure_ready(user_id)
        now = timestamp or time_utils.to_iso_utc()
        clean_pid = _clean_persona(persona_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO long_term_memories (
                    user_id, persona_id, category, content, source_excerpt, keywords,
                    importance, strength, access_count, status,
                    created_at, updated_at, last_accessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    clean_pid,
                    category,
                    content.strip(),
                    source_excerpt[:120],
                    keywords,
                    float(importance),
                    float(strength),
                    status,
                    now,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM long_term_memories WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    def update_memory(
        self,
        user_id: str,
        memory_id: int,
        *,
        persona_id: Optional[str] = None,
        **fields: Any,
    ) -> Optional[dict[str, Any]]:
        self.ensure_ready(user_id)
        clean_pid = _clean_optional_persona(persona_id)
        allowed = {
            "category",
            "content",
            "source_excerpt",
            "keywords",
            "importance",
            "strength",
            "access_count",
            "status",
            "updated_at",
            "last_accessed_at",
        }
        updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not updates:
            return self.get_memory(user_id, memory_id, persona_id=clean_pid)
        updates.setdefault("updated_at", time_utils.to_iso_utc())
        assignments = ", ".join(f"{col} = ?" for col in updates)
        where_clauses = ["user_id = ?", "id = ?"]
        params: list[Any] = [*updates.values(), user_id, int(memory_id)]
        if clean_pid:
            where_clauses.append("persona_id = ?")
            params.append(clean_pid)
        with closing(self._db.connect(user_id)) as conn, conn:
            row = conn.execute(
                f"UPDATE long_term_memories SET {assignments} WHERE {' AND '.join(where_clauses)} RETURNING *",
                params,
            ).fetchone()
        return dict(row) if row is not None else None

    def delete_memory(
        self,
        user_id: str,
        memory_id: int,
        *,
        persona_id: Optional[str] = None,
    ) -> bool:
        self.ensure_ready(user_id)
        clauses = ["user_id = ?", "id = ?"]
        params: list[Any] = [user_id, int(memory_id)]
        clean_pid = _clean_optional_persona(persona_id)
        if clean_pid:
            clauses.append("persona_id = ?")
            params.append(clean_pid)
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                f"DELETE FROM long_term_memories WHERE {' AND '.join(clauses)}",
                params,
            )
            return cur.rowcount > 0

    def search_memories_fts(
        self,
        user_id: str,
        query: str,
        *,
        persona_id: Optional[str] = None,
        statuses: tuple[str, ...] = ("active", "pinned"),
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Search user-isolated memories via SQLite FTS5 trigram BM25 with short-term fallback."""
        self.ensure_ready(user_id)
        safe_limit = max(1, min(100, int(limit)))
        fts_expr, explicit_short, fallback_bigrams = build_fts5_trigram_query(query)
        if not fts_expr and not explicit_short and not fallback_bigrams:
            return []

        m_clauses = ["m.user_id = ?"]
        m_params: list[Any] = [user_id]
        l_clauses = ["user_id = ?"]
        l_params: list[Any] = [user_id]

        clean_pid = _clean_optional_persona(persona_id)
        if clean_pid:
            m_clauses.append("m.persona_id = ?")
            m_params.append(clean_pid)
            l_clauses.append("persona_id = ?")
            l_params.append(clean_pid)

        clean_statuses = tuple(s for s in statuses if s)
        if clean_statuses:
            placeholders = ", ".join("?" for _ in clean_statuses)
            m_clauses.append(f"m.status IN ({placeholders})")
            m_params.extend(clean_statuses)
            l_clauses.append(f"status IN ({placeholders})")
            l_params.extend(clean_statuses)

        results: list[dict[str, Any]] = []
        seen_ids: set[int] = set()

        with closing(self._db.connect(user_id)) as conn:
            if fts_expr:
                try:
                    rows = conn.execute(
                        f"""
                        SELECT m.*, bm25(memory_fts, 1.0, 1.4, 0.0) AS fts_rank
                        FROM memory_fts
                        JOIN long_term_memories m ON m.id = memory_fts.rowid
                        WHERE memory_fts MATCH ? AND {' AND '.join(m_clauses)}
                        ORDER BY fts_rank ASC, m.importance DESC, m.id DESC
                        LIMIT ?
                        """,
                        [fts_expr, *m_params, safe_limit],
                    ).fetchall()
                    for r in rows:
                        item = dict(r)
                        item["fts_rank"] = (
                            float(item["fts_rank"]) if item.get("fts_rank") is not None else 0.0
                        )
                        item["match_source"] = "fts5"
                        results.append(item)
                        seen_ids.add(int(item["id"]))
                except sqlite3.OperationalError as exc:
                    _LOGGER.warning("FTS5 memory search failed for user %s: %s", user_id, exc)

            like_terms = (
                explicit_short
                if explicit_short
                else (fallback_bigrams if not results else [])
            )
            if like_terms and len(results) < safe_limit:
                or_parts: list[str] = []
                or_params: list[Any] = []
                for term in like_terms:
                    pat = f"%{_escape_like(term)}%"
                    or_parts.append(
                        "(content LIKE ? ESCAPE '\\' OR keywords LIKE ? ESCAPE '\\' OR source_excerpt LIKE ? ESCAPE '\\')"
                    )
                    or_params.extend([pat, pat, pat])
                like_rows = conn.execute(
                    f"""
                    SELECT * FROM long_term_memories
                    WHERE {' AND '.join(l_clauses)} AND ({' OR '.join(or_parts)})
                    ORDER BY CASE status WHEN 'pinned' THEN 0 WHEN 'active' THEN 1 ELSE 2 END, importance DESC, id DESC
                    LIMIT ?
                    """,
                    [*l_params, *or_params, safe_limit + len(seen_ids)],
                ).fetchall()
                for r in like_rows:
                    if len(results) >= safe_limit:
                        break
                    rid = int(r["id"])
                    if rid in seen_ids:
                        continue
                    item = dict(r)
                    item["fts_rank"] = None
                    item["match_source"] = "like_fallback"
                    results.append(item)
                    seen_ids.add(rid)

        return results[:safe_limit]

    def list_core_memories(
        self,
        user_id: str,
        *,
        persona_id: Optional[str] = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Return pinned or high-importance promise/preference memories for core fallback."""
        self.ensure_ready(user_id)
        safe_limit = max(1, min(100, int(limit)))
        clauses = [
            "user_id = ?",
            "(status = 'pinned' OR (status = 'active' AND category IN ('promise', 'preference') AND importance >= 0.7))",
        ]
        params: list[Any] = [user_id]
        clean_pid = _clean_optional_persona(persona_id)
        if clean_pid:
            clauses.append("persona_id = ?")
            params.append(clean_pid)
        params.append(safe_limit)
        with closing(self._db.connect(user_id)) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM long_term_memories
                WHERE {' AND '.join(clauses)}
                ORDER BY CASE status WHEN 'pinned' THEN 0 ELSE 1 END, importance DESC, id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def rebuild_memory_fts(self, user_id: Optional[str] = None) -> int:
        """Rebuild the memory_fts index from long_term_memories and return indexed row count."""
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            conn.execute("DELETE FROM memory_fts")
            conn.execute(
                """
                INSERT INTO memory_fts(rowid, content, tags, created_at)
                SELECT
                    m.id,
                    coalesce(m.content, ''),
                    trim(
                        coalesce(m.category, '') || ' ' || replace(coalesce(m.keywords, ''), ',', ' ') ||
                        CASE WHEN coalesce(m.source_excerpt, '') != '' THEN ' ' || m.source_excerpt ELSE '' END
                    ),
                    coalesce(m.created_at, '')
                FROM long_term_memories m
                """
            )
            row = conn.execute("SELECT COUNT(*) AS cnt FROM memory_fts").fetchone()
        return int(row["cnt"]) if row else 0

    def get_memory_meta(self, user_id: str, key: str, default: str = "") -> str:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn:
            row = conn.execute(
                "SELECT value FROM memory_meta WHERE user_id = ? AND key = ?",
                (user_id, key),
            ).fetchone()
        return str(row["value"]) if row is not None else default

    def set_memory_meta(self, user_id: str, key: str, value: str) -> None:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            conn.execute(
                """
                INSERT INTO memory_meta (user_id, key, value)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, key) DO UPDATE SET value = excluded.value
                """,
                (user_id, key, str(value)),
            )

    def add_short_term_memory(
        self,
        user_id: str,
        content: str,
        *,
        memory_type: str = "short_term",
        created_at: Optional[str] = None,
    ) -> dict[str, Any]:
        self.ensure_ready(user_id)
        ts = created_at or time_utils.to_iso_utc()
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO short_term_memories (user_id, memory_type, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, memory_type, content, ts),
            )
            row = conn.execute(
                "SELECT * FROM short_term_memories WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    def get_latest_short_term_memory(
        self, user_id: str, *, cutoff_iso: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn:
            if cutoff_iso:
                row = conn.execute(
                    """
                    SELECT * FROM short_term_memories
                    WHERE user_id = ? AND memory_type = 'short_term' AND created_at >= ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (user_id, cutoff_iso),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM short_term_memories
                    WHERE user_id = ? AND memory_type = 'short_term'
                    ORDER BY id DESC LIMIT 1
                    """,
                    (user_id,),
                ).fetchone()
        return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # Reminders (user_id isolated, atomic claiming)
    # ------------------------------------------------------------------
    def create_reminder(
        self,
        user_id: str,
        *,
        title: str,
        due_at: str,
        repeat_rule: str = "none",
        note: str = "",
        channel: str = "all",
        source: str = "chat",
        created_at: Optional[str] = None,
    ) -> dict[str, Any]:
        self.ensure_ready(user_id)
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("title must not be empty")
        if repeat_rule not in _REPEAT_RULES:
            raise ValueError(f"Invalid repeat rule: {repeat_rule}")
        now_s = created_at or datetime.now().strftime(_TIMESTAMP_FMT)
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO reminders (
                    user_id, channel, title, note, due_at, repeat_rule, status, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (user_id, channel, clean_title, note, due_at, repeat_rule, source, now_s),
            )
            row = conn.execute(
                "SELECT * FROM reminders WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    def list_reminders(
        self, user_id: str, *, status: str = "pending", limit: int = 50
    ) -> list[dict[str, Any]]:
        self.ensure_ready(user_id)
        safe_limit = max(1, min(200, int(limit)))
        with closing(self._db.connect(user_id)) as conn:
            if status == "all":
                rows = conn.execute(
                    "SELECT * FROM reminders WHERE user_id = ? ORDER BY due_at, id LIMIT ?",
                    (user_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM reminders
                    WHERE user_id = ? AND status = ?
                    ORDER BY due_at, id LIMIT ?
                    """,
                    (user_id, status, safe_limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_reminder(self, user_id: str, reminder_id: int) -> Optional[dict[str, Any]]:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn:
            row = conn.execute(
                "SELECT * FROM reminders WHERE user_id = ? AND id = ?",
                (user_id, int(reminder_id)),
            ).fetchone()
        return dict(row) if row is not None else None

    def cancel_reminder(self, user_id: str, reminder_id: int) -> Optional[dict[str, Any]]:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            row = conn.execute(
                """
                UPDATE reminders SET status = 'cancelled'
                WHERE user_id = ? AND id = ?
                RETURNING *
                """,
                (user_id, int(reminder_id)),
            ).fetchone()
        return dict(row) if row is not None else None

    def delete_reminder(self, user_id: str, reminder_id: int) -> bool:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                "DELETE FROM reminders WHERE user_id = ? AND id = ?",
                (user_id, int(reminder_id)),
            )
            return cur.rowcount > 0

    def claim_due_reminders(
        self, user_id: str, now_local: datetime
    ) -> list[dict[str, Any]]:
        """Atomically claim pending reminders due at or before now_local for one user."""
        self.ensure_ready(user_id)
        base_now = now_local.replace(tzinfo=None, microsecond=0)
        now_str = base_now.strftime(_TIMESTAMP_FMT)
        with closing(self._db.connect(user_id)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM reminders
                    WHERE user_id = ? AND status = 'pending' AND due_at <= ?
                    ORDER BY due_at, id
                    """,
                    (user_id, now_str),
                ).fetchall()
            ]
            for row in rows:
                if row["repeat_rule"] == "none":
                    conn.execute(
                        "UPDATE reminders SET status = 'fired', fired_at = ? WHERE id = ?",
                        (now_str, row["id"]),
                    )
                else:
                    current_due = datetime.strptime(row["due_at"], _TIMESTAMP_FMT)
                    next_due = _advance_repeat_due(current_due, row["repeat_rule"], base_now)
                    conn.execute(
                        "UPDATE reminders SET due_at = ?, fired_at = ? WHERE id = ?",
                        (next_due.strftime(_TIMESTAMP_FMT), now_str, row["id"]),
                    )
        return rows

    def list_users_with_pending_reminders(self) -> list[str]:
        self.ensure_ready()
        users: set[str] = set()
        for conn in self._db.iter_connections():
            with closing(conn):
                rows = conn.execute(
                    "SELECT DISTINCT user_id FROM reminders WHERE status = 'pending' ORDER BY user_id"
                ).fetchall()
                for r in rows:
                    users.add(str(r["user_id"]))
        return sorted(users)

    def get_last_user_activity_utc(
        self, user_id: str, *, timezone_name: str = time_utils.DEFAULT_TIMEZONE
    ) -> Optional[str]:
        """Return latest UTC ISO timestamp across presence, user chat, and activity events."""
        self.ensure_ready(user_id)
        candidates: list[datetime] = []
        with closing(self._db.connect(user_id)) as conn:
            pres = conn.execute(
                "SELECT last_active_at FROM user_presence WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if pres and pres["last_active_at"]:
                dt = time_utils.parse_timestamp(str(pres["last_active_at"]), timezone_name)
                if dt is not None:
                    candidates.append(dt)

            chat = conn.execute(
                """
                SELECT created_at FROM chat_messages
                WHERE user_id = ? AND role = 'user'
                ORDER BY id DESC LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            if chat and chat["created_at"]:
                dt = time_utils.parse_timestamp(str(chat["created_at"]), timezone_name)
                if dt is not None:
                    candidates.append(dt)

            act = conn.execute(
                """
                SELECT timestamp FROM activity_events
                WHERE user_id = ?
                ORDER BY timestamp DESC, id DESC LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            if act and act["timestamp"]:
                dt = time_utils.parse_timestamp(str(act["timestamp"]), timezone_name)
                if dt is not None:
                    candidates.append(dt)

        if not candidates:
            return None
        latest = max(dt.astimezone(time_utils.timezone.utc) for dt in candidates)
        return time_utils.to_iso_utc(latest)

    # ------------------------------------------------------------------
    # Activity Events & Devices
    # ------------------------------------------------------------------
    def log_activity_event(
        self,
        user_id: str,
        *,
        event_type: str,
        channel: str = "unknown",
        device_id: str = "",
        process_name: str = "",
        window_title: str = "",
        payload: Optional[dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> dict[str, Any]:
        self.ensure_ready(user_id)
        ts = time_utils.to_iso_utc(time_utils.parse_iso_utc(timestamp)) if timestamp else time_utils.to_iso_utc()
        payload_json = _dumps_json(payload or {})
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO activity_events (
                    user_id, channel, device_id, event_type,
                    process_name, window_title, payload_json, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, channel, device_id, event_type, process_name, window_title, payload_json, ts),
            )
            row = conn.execute(
                "SELECT * FROM activity_events WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return self._activity_from_row(row)

    def get_recent_activity_events(
        self,
        user_id: str,
        *,
        cutoff_iso: Optional[str] = None,
        limit: int = 40,
        event_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        self.ensure_ready(user_id)
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        if cutoff_iso:
            clauses.append("timestamp >= ?")
            params.append(cutoff_iso)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        params.append(max(1, min(200, int(limit))))
        with closing(self._db.connect(user_id)) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM activity_events
                WHERE {' AND '.join(clauses)}
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._activity_from_row(r) for r in reversed(rows)]

    @staticmethod
    def _activity_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["payload"] = _loads_json(data.pop("payload_json", "{}"), {})
        return data

    def upsert_device(
        self,
        user_id: str,
        device_id: str,
        *,
        name: Optional[str] = None,
        device_type: Optional[str] = None,
        platform: Optional[str] = None,
        status: str = "active",
        current_app: str = "",
        window_title: str = "",
        battery_pct: Optional[int] = None,
        charging: Optional[bool] = None,
        network: str = "",
        location_hint: str = "",
        capabilities: Optional[list[Any]] = None,
        meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self.ensure_ready(user_id)
        now = time_utils.to_iso_utc()
        cap_json = _dumps_json(capabilities, "[]") if capabilities is not None else None
        meta_json = _dumps_json(meta, "{}") if meta is not None else None
        charging_int = None if charging is None else int(bool(charging))
        with closing(self._db.connect(user_id)) as conn, conn:
            row = conn.execute(
                """
                INSERT INTO devices (
                    user_id, device_id, name, device_type, platform, status,
                    current_app, window_title, battery_pct, charging, network,
                    location_hint, capabilities_json, meta_json, last_seen, created_at
                )
                VALUES (
                    :user_id, :device_id, COALESCE(:name, :device_id),
                    COALESCE(:device_type, 'unknown'), COALESCE(:platform, ''),
                    :status, :current_app, :window_title, :battery_pct, :charging,
                    :network, :location_hint, COALESCE(:capabilities_json, '[]'),
                    COALESCE(:meta_json, '{}'), :now, :now
                )
                ON CONFLICT(user_id, device_id) DO UPDATE SET
                    name = COALESCE(:name, devices.name),
                    device_type = COALESCE(:device_type, devices.device_type),
                    platform = COALESCE(:platform, devices.platform),
                    status = excluded.status,
                    current_app = excluded.current_app,
                    window_title = excluded.window_title,
                    battery_pct = excluded.battery_pct,
                    charging = excluded.charging,
                    network = excluded.network,
                    location_hint = excluded.location_hint,
                    capabilities_json = COALESCE(:capabilities_json, devices.capabilities_json),
                    meta_json = COALESCE(:meta_json, devices.meta_json),
                    last_seen = excluded.last_seen
                RETURNING *
                """,
                {
                    "user_id": user_id,
                    "device_id": device_id,
                    "name": name,
                    "device_type": device_type,
                    "platform": platform,
                    "status": status,
                    "current_app": current_app,
                    "window_title": window_title,
                    "battery_pct": battery_pct,
                    "charging": charging_int,
                    "network": network,
                    "location_hint": location_hint,
                    "capabilities_json": cap_json,
                    "meta_json": meta_json,
                    "now": now,
                },
            ).fetchone()
        return self._device_from_row(row)

    def list_devices(self, user_id: str, *, online_window_seconds: int = 90) -> list[dict[str, Any]]:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn:
            rows = conn.execute(
                "SELECT * FROM devices WHERE user_id = ? ORDER BY last_seen DESC",
                (user_id,),
            ).fetchall()
        now = time_utils.now_utc()
        items = []
        for row in rows:
            item = self._device_from_row(row)
            age = (now - time_utils.parse_iso_utc(item["last_seen"])).total_seconds()
            item["seconds_ago"] = max(0, int(age))
            item["online"] = not item["revoked"] and item["seconds_ago"] <= online_window_seconds
            items.append(item)
        return items

    @staticmethod
    def _device_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["capabilities"] = _loads_json(data.pop("capabilities_json", "[]"), [])
        data["meta"] = _loads_json(data.pop("meta_json", "{}"), {})
        if data["charging"] is not None:
            data["charging"] = bool(data["charging"])
        data["revoked"] = bool(data["revoked"])
        return data

    # ------------------------------------------------------------------
    # Tool Approvals
    # ------------------------------------------------------------------
    def create_approval(
        self,
        user_id: str,
        *,
        channel: str,
        tool_name: str,
        summary: str,
        args: Optional[dict[str, Any]] = None,
        target_device_id: str = "",
        risk: str = "confirm",
        status: str = "pending",
        result: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self.ensure_ready(user_id)
        now = time_utils.to_iso_utc()
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO tool_approvals (
                    user_id, channel, tool_name, target_device_id, risk,
                    summary, args_json, status, result_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    channel,
                    tool_name,
                    target_device_id,
                    risk,
                    summary,
                    _dumps_json(args or {}),
                    status,
                    _dumps_json(result) if result is not None else "",
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM tool_approvals WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return self._approval_from_row(row)

    def get_approval(self, user_id: str, approval_id: int) -> Optional[dict[str, Any]]:
        self.ensure_ready(user_id)
        with closing(self._db.connect(user_id)) as conn:
            row = conn.execute(
                "SELECT * FROM tool_approvals WHERE user_id = ? AND id = ?",
                (user_id, int(approval_id)),
            ).fetchone()
        return self._approval_from_row(row) if row is not None else None

    def get_latest_pending_approval(
        self, user_id: str, *, ttl_minutes: int = 5
    ) -> Optional[dict[str, Any]]:
        self.expire_stale_approvals(ttl_minutes=ttl_minutes, user_id=user_id)
        with closing(self._db.connect(user_id)) as conn:
            row = conn.execute(
                """
                SELECT * FROM tool_approvals
                WHERE user_id = ? AND status = 'pending'
                ORDER BY id DESC LIMIT 1
                """,
                (user_id,),
            ).fetchone()
        return self._approval_from_row(row) if row is not None else None

    def update_approval_status(
        self,
        user_id: str,
        approval_id: int,
        status: str,
        result: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        self.ensure_ready(user_id)
        now = time_utils.to_iso_utc()
        res_json = _dumps_json(result) if result is not None else ""
        with closing(self._db.connect(user_id)) as conn, conn:
            row = conn.execute(
                """
                UPDATE tool_approvals
                SET status = ?, result_json = ?, updated_at = ?
                WHERE user_id = ? AND id = ?
                RETURNING *
                """,
                (status, res_json, now, user_id, int(approval_id)),
            ).fetchone()
        return self._approval_from_row(row) if row is not None else None

    def expire_stale_approvals(
        self, *, ttl_minutes: int = 5, user_id: Optional[str] = None
    ) -> int:
        self.ensure_ready(user_id)
        now_dt = time_utils.now_utc()
        cutoff = time_utils.to_iso_utc(now_dt - timedelta(minutes=max(1, ttl_minutes)))
        now_s = time_utils.to_iso_utc(now_dt)
        if user_id is not None:
            with closing(self._db.connect(user_id)) as conn, conn:
                cur = conn.execute(
                    """
                    UPDATE tool_approvals
                    SET status = 'expired', updated_at = ?
                    WHERE user_id = ? AND status = 'pending' AND created_at < ?
                    """,
                    (now_s, user_id, cutoff),
                )
                return int(cur.rowcount or 0)
        total = 0
        for conn in self._db.iter_connections():
            with closing(conn), conn:
                cur = conn.execute(
                    """
                    UPDATE tool_approvals
                    SET status = 'expired', updated_at = ?
                    WHERE status = 'pending' AND created_at < ?
                    """,
                    (now_s, cutoff),
                )
                total += int(cur.rowcount or 0)
        return total

    @staticmethod
    def _approval_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["args"] = _loads_json(data.pop("args_json", "{}"), {})
        data["result"] = _loads_json(data.pop("result_json", ""), {})
        return data

    # ------------------------------------------------------------------
    # Usage & Background LLM Circuit Breaker
    # ------------------------------------------------------------------
    def record_usage(
        self,
        *,
        user_id: str,
        channel: str,
        source: str,
        model: str,
        is_background: bool = False,
        requests: int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        total_tokens: int = 0,
        usage_date: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> int:
        self.ensure_ready(user_id)
        now_iso = created_at or time_utils.to_iso_utc()
        date_str = usage_date or time_utils.local_date_str()
        p_tok = max(0, int(prompt_tokens))
        c_tok = max(0, int(completion_tokens))
        ca_tok = max(0, int(cached_tokens))
        tot = max(0, int(total_tokens)) if total_tokens else p_tok + c_tok
        with closing(self._db.connect(user_id)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO usage_records (
                    user_id, channel, source, model, is_background, requests,
                    prompt_tokens, completion_tokens, cached_tokens, total_tokens,
                    usage_date, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    channel,
                    source,
                    model,
                    int(bool(is_background)),
                    max(1, int(requests)),
                    p_tok,
                    c_tok,
                    ca_tok,
                    tot,
                    date_str,
                    now_iso,
                ),
            )
            return int(cur.lastrowid)

    def count_daily_background_llm_calls(self, usage_date: str) -> int:
        """Count background autonomous LLM calls across all users for circuit breaker checks."""
        self.ensure_ready()
        total = 0
        for conn in self._db.iter_connections():
            with closing(conn):
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(requests), 0) AS cnt
                    FROM usage_records
                    WHERE usage_date = ? AND is_background = 1
                    """,
                    (usage_date,),
                ).fetchone()
                if row is not None:
                    total += int(row["cnt"])
        return total

    def get_usage_stats(
        self,
        *,
        scope: str = "day",
        user_id: Optional[str] = None,
        now_date: Optional[str] = None,
    ) -> dict[str, Any]:
        if scope not in {"day", "month", "all"}:
            raise ValueError("scope must be day, month, or all")
        self.ensure_ready(user_id)
        ref_date = now_date or time_utils.local_date_str()
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if scope == "day":
            clauses.append("usage_date = ?")
            params.append(ref_date)
        elif scope == "month":
            clauses.append("usage_date LIKE ?")
            params.append(f"{ref_date[:7]}-%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        totals = {
            "scope": scope,
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
            "background_requests": 0,
            "by_source": {},
            "by_model": {},
        }
        rows: list[sqlite3.Row] = []
        conns = [self._db.connect(user_id)] if user_id else self._db.iter_connections()
        for conn in conns:
            with closing(conn):
                rows.extend(
                    conn.execute(f"SELECT * FROM usage_records {where_sql}", params).fetchall()
                )

        for row in rows:
            req = int(row["requests"])
            p_tok = int(row["prompt_tokens"])
            c_tok = int(row["completion_tokens"])
            ca_tok = int(row["cached_tokens"])
            t_tok = int(row["total_tokens"])
            totals["requests"] += req
            totals["prompt_tokens"] += p_tok
            totals["completion_tokens"] += c_tok
            totals["cached_tokens"] += ca_tok
            totals["total_tokens"] += t_tok
            if row["is_background"]:
                totals["background_requests"] += req

            for group_col, bucket_key in (("source", "by_source"), ("model", "by_model")):
                name = str(row[group_col])
                bucket = totals[bucket_key].setdefault(
                    name,
                    {
                        "requests": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cached_tokens": 0,
                        "total_tokens": 0,
                    },
                )
                bucket["requests"] += req
                bucket["prompt_tokens"] += p_tok
                bucket["completion_tokens"] += c_tok
                bucket["cached_tokens"] += ca_tok
                bucket["total_tokens"] += t_tok

        prompt_total = totals["prompt_tokens"]
        totals["cache_hit_rate"] = totals["cached_tokens"] / prompt_total if prompt_total else 0.0
        return totals
