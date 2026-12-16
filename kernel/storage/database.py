"""Unified SQLite WAL database connection manager and v2 schema definition."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from threading import RLock
from typing import Union

from kernel import time_utils

SCHEMA_VERSION = 4
SCHEMA_NAME = "v2_continuous_emotion_3d"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personas (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    system_prompt TEXT NOT NULL,
    life_profile TEXT NOT NULL DEFAULT '',
    existence_mode TEXT NOT NULL DEFAULT 'digital_ai',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    active_persona_id TEXT NOT NULL DEFAULT 'persona_e6ed39b6',
    timezone TEXT NOT NULL DEFAULT 'Europe/Madrid',
    city TEXT NOT NULL DEFAULT '',
    sleep_mode INTEGER NOT NULL DEFAULT 0,
    proactive_enabled INTEGER NOT NULL DEFAULT 1,
    memory_enabled INTEGER NOT NULL DEFAULT 1,
    settings_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_presence (
    user_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'AWAY',
    last_active_at TEXT NOT NULL DEFAULT '',
    last_left_at TEXT NOT NULL DEFAULT '',
    last_greeted_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL DEFAULT 'persona_e6ed39b6',
    channel TEXT NOT NULL DEFAULT 'web',
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    action TEXT NOT NULL DEFAULT '',
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_user_id
    ON chat_messages (user_id, id DESC);

CREATE TABLE IF NOT EXISTS long_term_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL DEFAULT 'default',
    category TEXT NOT NULL DEFAULT 'fact',
    content TEXT NOT NULL,
    source_excerpt TEXT NOT NULL DEFAULT '',
    keywords TEXT NOT NULL DEFAULT '',
    importance REAL NOT NULL DEFAULT 0.6,
    strength REAL NOT NULL DEFAULT 1.0,
    access_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_accessed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ltm_user_persona_status
    ON long_term_memories (user_id, persona_id, status);
CREATE INDEX IF NOT EXISTS idx_ltm_persona_status
    ON long_term_memories (persona_id, status, id DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    content,
    tags,
    created_at UNINDEXED,
    tokenize = 'trigram'
);

CREATE TRIGGER IF NOT EXISTS trg_ltm_fts_insert
AFTER INSERT ON long_term_memories
BEGIN
    DELETE FROM memory_fts WHERE rowid = NEW.id;
    INSERT INTO memory_fts(rowid, content, tags, created_at)
    VALUES (
        NEW.id,
        coalesce(NEW.content, ''),
        trim(
            coalesce(NEW.category, '') || ' ' || replace(coalesce(NEW.keywords, ''), ',', ' ') ||
            CASE WHEN coalesce(NEW.source_excerpt, '') != '' THEN ' ' || NEW.source_excerpt ELSE '' END
        ),
        coalesce(NEW.created_at, '')
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_ltm_fts_update
AFTER UPDATE OF content, category, keywords, source_excerpt, created_at ON long_term_memories
BEGIN
    DELETE FROM memory_fts WHERE rowid = OLD.id;
    INSERT INTO memory_fts(rowid, content, tags, created_at)
    VALUES (
        NEW.id,
        coalesce(NEW.content, ''),
        trim(
            coalesce(NEW.category, '') || ' ' || replace(coalesce(NEW.keywords, ''), ',', ' ') ||
            CASE WHEN coalesce(NEW.source_excerpt, '') != '' THEN ' ' || NEW.source_excerpt ELSE '' END
        ),
        coalesce(NEW.created_at, '')
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_ltm_fts_delete
AFTER DELETE ON long_term_memories
BEGIN
    DELETE FROM memory_fts WHERE rowid = OLD.id;
END;

CREATE TABLE IF NOT EXISTS short_term_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    memory_type TEXT NOT NULL DEFAULT 'short_term',
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stm_user_created
    ON short_term_memories (user_id, id DESC);

CREATE TABLE IF NOT EXISTS memory_meta (
    user_id TEXT NOT NULL DEFAULT 'owner',
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (user_id, key)
);

CREATE TABLE IF NOT EXISTS ai_emotion_state (
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    energy REAL NOT NULL,
    mood_score REAL NOT NULL,
    annoyance REAL NOT NULL,
    loneliness REAL NOT NULL,
    affection REAL NOT NULL,
    valence REAL NOT NULL DEFAULT 0.62,
    energy_norm REAL NOT NULL DEFAULT 0.78,
    trust REAL NOT NULL DEFAULT 0.65,
    cold_streak INTEGER NOT NULL DEFAULT 0,
    conflict_active INTEGER NOT NULL DEFAULT 0,
    friction_started_at TEXT NOT NULL DEFAULT '',
    last_rule TEXT NOT NULL DEFAULT 'init',
    last_reason TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, persona_id)
);

CREATE TABLE IF NOT EXISTS ai_life_state (
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    activity TEXT NOT NULL,
    mood TEXT NOT NULL,
    thought TEXT NOT NULL DEFAULT '',
    day_period TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, persona_id)
);

CREATE TABLE IF NOT EXISTS ai_life_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    day_period TEXT NOT NULL DEFAULT '',
    activity TEXT NOT NULL,
    mood TEXT NOT NULL,
    diary_note TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_life_events_user_persona
    ON ai_life_events (user_id, persona_id, id DESC);

CREATE TABLE IF NOT EXISTS companion_bond (
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    first_met_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    warm_moments_count INTEGER NOT NULL DEFAULT 0,
    late_night_count INTEGER NOT NULL DEFAULT 0,
    last_ritual_date TEXT NOT NULL DEFAULT '',
    last_ritual_slot TEXT NOT NULL DEFAULT '',
    last_letter_date TEXT NOT NULL DEFAULT '',
    last_late_night_date TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (user_id, persona_id)
);

CREATE TABLE IF NOT EXISTS companion_letters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    mood TEXT NOT NULL DEFAULT '',
    referenced_memories TEXT NOT NULL DEFAULT '',
    trigger_type TEXT NOT NULL DEFAULT 'daily_note',
    is_read INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_letters_user_persona
    ON companion_letters (user_id, persona_id, id DESC);

CREATE TABLE IF NOT EXISTS companion_milestones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    title TEXT NOT NULL,
    date_str TEXT NOT NULL,
    recurring TEXT NOT NULL DEFAULT 'yearly',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_milestones_user_persona
    ON companion_milestones (user_id, persona_id, id);

CREATE TABLE IF NOT EXISTS companion_followups (
    user_id TEXT NOT NULL DEFAULT 'owner',
    memory_id INTEGER NOT NULL,
    persona_id TEXT NOT NULL,
    last_followed_at TEXT NOT NULL,
    PRIMARY KEY (user_id, memory_id)
);

CREATE TABLE IF NOT EXISTS cyber_mind_state (
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    inner_feeling TEXT NOT NULL DEFAULT '',
    user_subtext TEXT NOT NULL DEFAULT '',
    attention_focus TEXT NOT NULL DEFAULT '',
    curiosity_seed TEXT NOT NULL DEFAULT '',
    current_room TEXT NOT NULL DEFAULT '',
    energy_sense TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, persona_id)
);

CREATE TABLE IF NOT EXISTS cyber_impressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'habit',
    confidence REAL NOT NULL DEFAULT 0.75,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cyber_impr_user_persona
    ON cyber_impressions (user_id, persona_id, confidence DESC, id DESC);

CREATE TABLE IF NOT EXISTS cyber_discoveries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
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
CREATE INDEX IF NOT EXISTS idx_cyber_disc_user_persona
    ON cyber_discoveries (user_id, persona_id, shared, id DESC);

CREATE TABLE IF NOT EXISTS cyber_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    entry_date TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    mood TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cyber_journal_user_persona
    ON cyber_journal (user_id, persona_id, id DESC);

CREATE TABLE IF NOT EXISTS cyber_stream (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    persona_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cyber_stream_user_persona
    ON cyber_stream (user_id, persona_id, id DESC);

CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    channel TEXT NOT NULL DEFAULT 'all',
    title TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    due_at TEXT NOT NULL,
    repeat_rule TEXT NOT NULL DEFAULT 'none',
    status TEXT NOT NULL DEFAULT 'pending',
    source TEXT NOT NULL DEFAULT 'chat',
    created_at TEXT NOT NULL,
    fired_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_reminders_status_due_at
    ON reminders (status, due_at);
CREATE INDEX IF NOT EXISTS idx_reminders_user_status
    ON reminders (user_id, status, due_at);

CREATE TABLE IF NOT EXISTS activity_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    channel TEXT NOT NULL DEFAULT 'unknown',
    device_id TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    process_name TEXT NOT NULL DEFAULT '',
    window_title TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_activity_user_ts
    ON activity_events (user_id, timestamp DESC, id DESC);

CREATE TABLE IF NOT EXISTS devices (
    user_id TEXT NOT NULL DEFAULT 'owner',
    device_id TEXT NOT NULL,
    name TEXT NOT NULL,
    device_type TEXT NOT NULL,
    platform TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    current_app TEXT NOT NULL DEFAULT '',
    window_title TEXT NOT NULL DEFAULT '',
    battery_pct INTEGER,
    charging INTEGER,
    network TEXT NOT NULL DEFAULT '',
    location_hint TEXT NOT NULL DEFAULT '',
    capabilities_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    last_seen TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, device_id)
);

CREATE TABLE IF NOT EXISTS tool_approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    channel TEXT NOT NULL DEFAULT 'web',
    tool_name TEXT NOT NULL,
    target_device_id TEXT NOT NULL DEFAULT '',
    risk TEXT NOT NULL DEFAULT 'confirm',
    summary TEXT NOT NULL,
    args_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    result_json TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_approvals_user_status
    ON tool_approvals (user_id, status, id DESC);

CREATE TABLE IF NOT EXISTS usage_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    channel TEXT NOT NULL DEFAULT 'web',
    source TEXT NOT NULL,
    model TEXT NOT NULL,
    is_background INTEGER NOT NULL DEFAULT 0,
    requests INTEGER NOT NULL DEFAULT 1,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    usage_date TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_date_bg
    ON usage_records (usage_date, is_background);
CREATE INDEX IF NOT EXISTS idx_usage_user_date
    ON usage_records (user_id, usage_date);
"""


def _ensure_legacy_memory_columns(conn: sqlite3.Connection) -> None:
    """Idempotently add missing isolation/metadata columns on legacy long_term_memories tables."""
    rows = conn.execute("PRAGMA table_info(long_term_memories)").fetchall()
    if not rows:
        return
    cols = {str(r[1]) for r in rows}
    if "user_id" not in cols:
        conn.execute(
            "ALTER TABLE long_term_memories ADD COLUMN user_id TEXT NOT NULL DEFAULT 'owner'"
        )
    if "persona_id" not in cols:
        conn.execute(
            "ALTER TABLE long_term_memories ADD COLUMN persona_id TEXT NOT NULL DEFAULT 'default'"
        )
    if "category" not in cols:
        conn.execute(
            "ALTER TABLE long_term_memories ADD COLUMN category TEXT NOT NULL DEFAULT 'fact'"
        )
    if "source_excerpt" not in cols:
        conn.execute(
            "ALTER TABLE long_term_memories ADD COLUMN source_excerpt TEXT NOT NULL DEFAULT ''"
        )
    if "keywords" not in cols:
        conn.execute(
            "ALTER TABLE long_term_memories ADD COLUMN keywords TEXT NOT NULL DEFAULT ''"
        )
    if "status" not in cols:
        conn.execute(
            "ALTER TABLE long_term_memories ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"
        )
    conn.execute(
        "UPDATE long_term_memories SET persona_id = 'default' "
        "WHERE persona_id IS NULL OR trim(persona_id) = ''"
    )
    conn.execute(
        "UPDATE long_term_memories SET user_id = 'owner' "
        "WHERE user_id IS NULL OR trim(user_id) = ''"
    )


def _ensure_emotion_3d_columns(conn: sqlite3.Connection) -> None:
    """Idempotently add and backfill 3D continuous emotion columns on ai_emotion_state."""
    rows = conn.execute("PRAGMA table_info(ai_emotion_state)").fetchall()
    if not rows:
        return
    cols = {str(r[1]) for r in rows}
    if "valence" not in cols:
        conn.execute("ALTER TABLE ai_emotion_state ADD COLUMN valence REAL")
    if "energy_norm" not in cols:
        conn.execute("ALTER TABLE ai_emotion_state ADD COLUMN energy_norm REAL")
    if "trust" not in cols:
        conn.execute("ALTER TABLE ai_emotion_state ADD COLUMN trust REAL")
    if "cold_streak" not in cols:
        conn.execute(
            "ALTER TABLE ai_emotion_state ADD COLUMN cold_streak INTEGER NOT NULL DEFAULT 0"
        )
    if "conflict_active" not in cols:
        conn.execute(
            "ALTER TABLE ai_emotion_state ADD COLUMN conflict_active INTEGER NOT NULL DEFAULT 0"
        )
    if "friction_started_at" not in cols:
        conn.execute(
            "ALTER TABLE ai_emotion_state ADD COLUMN friction_started_at TEXT NOT NULL DEFAULT ''"
        )
    if "last_rule" not in cols:
        conn.execute(
            "ALTER TABLE ai_emotion_state ADD COLUMN last_rule TEXT NOT NULL DEFAULT ''"
        )
    conn.execute(
        """
        UPDATE ai_emotion_state
        SET
            valence = CASE
                WHEN valence IS NULL THEN min(1.0, max(0.0, 0.5 + coalesce(mood_score, 24.0) / 200.0))
                ELSE valence
            END,
            energy_norm = CASE
                WHEN energy_norm IS NULL THEN min(1.0, max(0.0, coalesce(energy, 78.0) / 100.0))
                ELSE energy_norm
            END,
            trust = CASE
                WHEN trust IS NULL THEN min(1.0, max(0.0, coalesce(affection, 65.0) / 100.0))
                ELSE trust
            END,
            cold_streak = coalesce(cold_streak, 0),
            conflict_active = CASE
                WHEN conflict_active IS NULL THEN CASE WHEN coalesce(annoyance, 0.0) >= 22.0 THEN 1 ELSE 0 END
                ELSE conflict_active
            END,
            friction_started_at = coalesce(friction_started_at, ''),
            last_rule = CASE
                WHEN last_rule IS NULL OR trim(last_rule) = '' THEN 'migrated_v3'
                ELSE last_rule
            END
        WHERE
            valence IS NULL
            OR energy_norm IS NULL
            OR trust IS NULL
            OR cold_streak IS NULL
            OR conflict_active IS NULL
            OR friction_started_at IS NULL
            OR last_rule IS NULL
            OR trim(last_rule) = ''
        """
    )


class KernelDatabase:
    """Manage SQLite WAL connections and schema initialization for yui_kernel.db."""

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
                _ensure_legacy_memory_columns(conn)
                _ensure_emotion_3d_columns(conn)
                conn.executescript(_SCHEMA_SQL)
                conn.execute(
                    "DELETE FROM memory_fts WHERE rowid NOT IN (SELECT id FROM long_term_memories)"
                )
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
                    WHERE m.id NOT IN (SELECT rowid FROM memory_fts)
                    """
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO schema_migrations (version, name, applied_at)
                    VALUES (?, ?, ?)
                    """,
                    (SCHEMA_VERSION, SCHEMA_NAME, time_utils.to_iso_utc()),
                )
            self._initialized = True
