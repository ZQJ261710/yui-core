"""Persist and describe the companion's inner life."""

import json
import logging
import unicodedata
from contextlib import closing
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from threading import Lock, Thread
from typing import Any

from brain import db, device_hub, time_utils
from brain.cyber.event_bus import event_bus
from brain.cyber.habitat import format_habitat_context, sense_cyber_habitat

_logger = logging.getLogger(__name__)
_mind_lock = Lock()
_appraisal_lock = Lock()
_appraisal_in_flight = False

_APPRAISAL_FIELDS = {
    "inner_feeling": "你此刻的内心感受",
    "user_subtext": "你听出来的言外之意",
    "attention_focus": "你此刻在意的事",
    "curiosity_seed": "你刚萌生的好奇",
}
_MIND_FIELDS = {*_APPRAISAL_FIELDS, "current_room", "energy_sense"}
_IMPRESSION_CATEGORIES = {"habit", "emotion", "preference", "bond", "growth"}


def init_cyber_db() -> None:
    """Create the inner-mind tables in the current database."""
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cyber_mind_state (
                persona_id TEXT PRIMARY KEY,
                inner_feeling TEXT NOT NULL DEFAULT '',
                user_subtext TEXT NOT NULL DEFAULT '',
                attention_focus TEXT NOT NULL DEFAULT '',
                curiosity_seed TEXT NOT NULL DEFAULT '',
                current_room TEXT NOT NULL DEFAULT '',
                energy_sense TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cyber_impressions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                content TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'habit',
                confidence REAL NOT NULL DEFAULT 0.75,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cyber_stream (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cyber_discoveries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                query TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                source_url TEXT NOT NULL DEFAULT '',
                thought TEXT NOT NULL DEFAULT '',
                shared INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cyber_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                entry_date TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                mood TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )


def record_stream(
    persona_id: str,
    kind: str,
    text: str,
    *,
    meta: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Append a stream item and retain the latest 200 for its persona."""
    created_at = db.to_iso_utc(now)
    meta_json = json.dumps(meta or {}, ensure_ascii=False)
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        cursor = conn.execute(
            """INSERT INTO cyber_stream (persona_id, kind, text, meta_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (persona_id, kind, text, meta_json, created_at),
        )
        conn.execute(
            """DELETE FROM cyber_stream WHERE id IN (
                   SELECT id FROM cyber_stream WHERE persona_id = ?
                   ORDER BY id DESC LIMIT -1 OFFSET 200
               )""",
            (persona_id,),
        )
        return {
            "id": cursor.lastrowid,
            "persona_id": persona_id,
            "kind": kind,
            "text": text,
            "meta": json.loads(meta_json),
            "created_at": created_at,
        }


def list_stream(persona_id: str, limit: int = 20) -> list[dict[str, Any]]:
    """Read recent stream items, treating invalid metadata as empty."""
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        rows = conn.execute(
            "SELECT * FROM cyber_stream WHERE persona_id = ? ORDER BY id DESC LIMIT ?",
            (persona_id, max(0, limit)),
        ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        try:
            meta = json.loads(item.pop("meta_json"))
        except (TypeError, ValueError, RecursionError):
            meta = {}
        item["meta"] = meta if isinstance(meta, dict) else {}
        items.append(item)
    return items


def get_mind_state(persona_id: str, now: datetime | None = None) -> dict[str, Any]:
    """Read the persona's state, creating it with empty values on first use."""
    return update_mind_state(persona_id, now=now)


def update_mind_state(
    persona_id: str, *, now: datetime | None = None, **fields: Any
) -> dict[str, Any]:
    """Update explicitly permitted fields and return the resulting state."""
    unknown_fields = fields.keys() - _MIND_FIELDS
    if unknown_fields:
        raise ValueError(f"Unknown mind state fields: {', '.join(sorted(unknown_fields))}")

    updated_at = db.to_iso_utc(now)
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO cyber_mind_state (persona_id, updated_at) VALUES (?, ?)",
            (persona_id, updated_at),
        )
        if fields:
            assignments = ", ".join(f"{field} = ?" for field in fields)
            values = [str(value).strip() if value is not None else "" for value in fields.values()]
            conn.execute(
                f"UPDATE cyber_mind_state SET {assignments}, updated_at = ? WHERE persona_id = ?",
                (*values, updated_at, persona_id),
            )
        return dict(conn.execute(
            "SELECT * FROM cyber_mind_state WHERE persona_id = ?", (persona_id,),
        ).fetchone())


def _normalize_impression(content: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", content).casefold().split())


def upsert_impression(
    persona_id: str,
    content: str,
    *,
    category: str = "habit",
    confidence: float = 0.75,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Merge a similar impression and retain the 30 highest-confidence entries."""
    content = content.strip()
    if not content:
        raise ValueError("Impression content cannot be empty")
    category = category.strip().casefold()
    if category not in _IMPRESSION_CATEGORIES:
        category = "habit"
    normalized = _normalize_impression(content)
    timestamp = db.to_iso_utc(now)
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        rows = conn.execute(
            "SELECT id, content FROM cyber_impressions WHERE persona_id = ? ORDER BY id DESC",
            (persona_id,),
        ).fetchall()
        impression_id = None
        for row in rows:
            existing = _normalize_impression(row["content"])
            if normalized == existing:
                impression_id = row["id"]
                break
            if impression_id is not None:
                continue
            shorter, longer = sorted((normalized, existing), key=len)
            substring_match = shorter in longer and len(shorter) / len(longer) >= 0.84
            similarity = SequenceMatcher(None, normalized, existing, autojunk=False)
            if substring_match or similarity.ratio() >= 0.84:
                impression_id = row["id"]

        if impression_id is None:
            cursor = conn.execute(
                """INSERT INTO cyber_impressions
                   (persona_id, content, category, confidence, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (persona_id, content, category, confidence, timestamp, timestamp),
            )
            impression_id = cursor.lastrowid
        else:
            conn.execute(
                "UPDATE cyber_impressions SET content = ?, confidence = ?, updated_at = ? WHERE id = ?",
                (content, confidence, timestamp, impression_id),
            )
        impression = conn.execute(
            "SELECT * FROM cyber_impressions WHERE id = ?", (impression_id,),
        ).fetchone()
        conn.execute(
            """DELETE FROM cyber_impressions WHERE id IN (
                   SELECT id FROM cyber_impressions WHERE persona_id = ?
                   ORDER BY confidence DESC, created_at DESC, id DESC LIMIT -1 OFFSET 30
               )""",
            (persona_id,),
        )
        return dict(impression)


def list_impressions(persona_id: str, limit: int = 15) -> list[dict[str, Any]]:
    """Read impressions in descending confidence and insertion order."""
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        rows = conn.execute(
            """SELECT * FROM cyber_impressions WHERE persona_id = ?
               ORDER BY confidence DESC, id DESC LIMIT ?""",
            (persona_id, max(0, limit)),
        ).fetchall()
        return [dict(row) for row in rows]


def delete_impression(impression_id: int) -> bool:
    """Delete an impression by ID and report whether it existed."""
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        return conn.execute(
            "DELETE FROM cyber_impressions WHERE id = ?", (impression_id,),
        ).rowcount > 0


def add_discovery(
    persona_id: str,
    *,
    topic: str,
    query: str,
    title: str,
    summary: str,
    source_url: str = "",
    thought: str = "",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Save an unshared discovery."""
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        cursor = conn.execute(
            """INSERT INTO cyber_discoveries
               (persona_id, topic, query, title, summary, source_url, thought, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (persona_id, topic, query, title, summary, source_url, thought, db.to_iso_utc(now)),
        )
        row = conn.execute(
            "SELECT * FROM cyber_discoveries WHERE id = ?", (cursor.lastrowid,),
        ).fetchone()
        return dict(row, shared=bool(row["shared"]))


def list_discoveries(
    persona_id: str, *, only_unshared: bool = False, limit: int = 15
) -> list[dict[str, Any]]:
    """Read recent discoveries, optionally filtering to unshared items."""
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        rows = conn.execute(
            """SELECT * FROM cyber_discoveries WHERE persona_id = ? AND (? = 0 OR shared = 0)
               ORDER BY id DESC LIMIT ?""",
            (persona_id, only_unshared, max(0, limit)),
        ).fetchall()
        return [dict(row, shared=bool(row["shared"])) for row in rows]


def mark_discovery_shared(discovery_id: int) -> dict[str, Any] | None:
    """Mark a discovery shared if it exists."""
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        conn.execute("UPDATE cyber_discoveries SET shared = 1 WHERE id = ?", (discovery_id,))
        row = conn.execute(
            "SELECT * FROM cyber_discoveries WHERE id = ?", (discovery_id,),
        ).fetchone()
        return dict(row, shared=bool(row["shared"])) if row is not None else None


def add_journal_entry(
    persona_id: str,
    *,
    title: str,
    content: str,
    mood: str = "",
    entry_date: str = "",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Save a journal entry, defaulting its date to the current local day."""
    now = now or time_utils.now_local()
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        cursor = conn.execute(
            """INSERT INTO cyber_journal (persona_id, entry_date, title, content, mood, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (persona_id, entry_date or now.date().isoformat(), title, content, mood, db.to_iso_utc(now)),
        )
        return dict(conn.execute(
            "SELECT * FROM cyber_journal WHERE id = ?", (cursor.lastrowid,),
        ).fetchone())


def list_journal(persona_id: str, limit: int = 14) -> list[dict[str, Any]]:
    """Read the most recently written journal entries."""
    init_cyber_db()
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        rows = conn.execute(
            "SELECT * FROM cyber_journal WHERE persona_id = ? ORDER BY id DESC LIMIT ?",
            (persona_id, max(0, limit)),
        ).fetchall()
        return [dict(row) for row in rows]


def appraise_chat_exchange(
    persona: dict[str, Any],
    user_text: str,
    assistant_reply: str,
    *,
    recent_history: list[dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Apply a model appraisal and publish the state change."""
    from brain import llm

    persona_id = persona["id"]
    appraisal = llm.appraise_cyber_exchange(
        persona=persona, user_text=user_text, assistant_reply=assistant_reply,
        recent_history=recent_history, mind_state=get_mind_state(persona_id, now=now), now=now,
    )
    if not isinstance(appraisal, dict) or not appraisal:
        return None

    fields = {
        key: appraisal[key] for key in _APPRAISAL_FIELDS if isinstance(appraisal.get(key), str)
    }
    state = update_mind_state(persona_id, now=now, **fields)
    impression = appraisal.get("impression")
    if isinstance(impression, str):
        impression = {"content": impression}
    if isinstance(impression, dict):
        content = impression.get("content")
        if isinstance(content, str) and content.strip():
            try:
                confidence = float(impression.get("confidence", 0.75))
            except (TypeError, ValueError, OverflowError):
                confidence = 0.75
            category = impression.get("category") or "habit"
            upsert_impression(
                persona_id, content, category=str(category),
                confidence=confidence if 0 <= confidence <= 1 else 0.75, now=now,
            )

    text = "；".join(value.strip() for value in fields.values() if value.strip())
    record_stream(persona_id, "appraisal", text[:240] or "回想了刚才的对话。", now=now)
    event_bus.publish("cyber_mind_updated", {"persona_id": persona_id})
    device_hub.publish_event("cyber_mind_updated", {"persona_id": persona_id})
    return state


def appraise_chat_async(
    persona: dict[str, Any],
    user_text: str,
    assistant_reply: str,
    *,
    recent_history: list[dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> bool:
    """Start an appraisal if the model is configured and the worker is idle."""
    from brain import llm

    global _appraisal_in_flight
    if not llm.has_api_key():
        return False

    def run() -> None:
        global _appraisal_in_flight
        try:
            appraise_chat_exchange(
                persona, user_text, assistant_reply, recent_history=recent_history, now=now,
            )
        except Exception:
            _logger.exception("Chat appraisal failed")
        finally:
            with _appraisal_lock:
                _appraisal_in_flight = False

    with _appraisal_lock:
        if _appraisal_in_flight:
            return False
        _appraisal_in_flight = True
    try:
        Thread(target=run, name="cyber-appraisal", daemon=True).start()
    except Exception:
        with _appraisal_lock:
            _appraisal_in_flight = False
        _logger.exception("Could not start chat appraisal")
        return False
    return True


def get_mind_snapshot(
    persona_id: str,
    *,
    active_window: dict[str, str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Collect inner life and habitat data for the console."""
    mind_state = get_mind_state(persona_id, now=now)
    with _mind_lock, closing(db.get_conn()) as conn, conn:
        unshared_count = conn.execute(
            "SELECT COUNT(*) FROM cyber_discoveries WHERE persona_id = ? AND shared = 0",
            (persona_id,),
        ).fetchone()[0]
    try:
        from brain import bond_engine

        companion_days = bond_engine.get_bond_summary(persona_id, now=now)["companion_days"]
    except Exception:
        companion_days = 0
    return {
        "persona_id": persona_id,
        "habitat": sense_cyber_habitat(now=now, active_window=active_window),
        "mind_state": mind_state,
        "impressions": list_impressions(persona_id),
        "discoveries": list_discoveries(persona_id),
        "unshared_discoveries_count": unshared_count,
        "journal": list_journal(persona_id),
        "stream": list_stream(persona_id),
        "companion_days": companion_days,
    }


def format_inner_mind_context(
    persona_id: str,
    *,
    active_window: dict[str, str] | None = None,
    now: datetime | None = None,
) -> str:
    """Build the inner-mind portion of a companion prompt."""
    now = now or time_utils.now_local()
    state = get_mind_state(persona_id, now=now)
    blocks = [format_habitat_context(sense_cyber_habitat(now=now, active_window=active_window))]
    blocks.extend(f"{label}：{state[key]}" for key, label in _APPRAISAL_FIELDS.items() if state[key])

    impressions = list_impressions(persona_id, limit=4)
    if impressions:
        blocks.append("你对他的了解与相处默契：" + "；".join(item["content"] for item in impressions))

    discoveries = list_discoveries(persona_id, only_unshared=True, limit=1)
    if discoveries:
        discovery = discoveries[0]
        thought = f"（你的感想：{discovery['thought']}）" if discovery["thought"] else ""
        blocks.append(
            f"你最近在赛博世界刚悄悄发现一件还没来得及跟他说的事：《{discovery['title']}》"
            f"— {discovery['summary']}{thought}，聊到相关话题或自然时可以顺口分享"
        )

    journal = list_journal(persona_id, limit=1)
    if journal:
        written_at = time_utils.parse_utc_to_local(journal[0]["created_at"])
        if written_at and timedelta(0) <= now.astimezone() - written_at <= timedelta(days=2):
            blocks.append(f"你最近写了一篇日记：《{journal[0]['title']}》")
    return "\n".join(filter(None, blocks))
