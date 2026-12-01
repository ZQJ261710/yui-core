import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "yui.db"


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def to_iso_utc(dt: Optional[datetime] = None) -> str:
    dt = dt or now_utc()
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                process_name TEXT NOT NULL,
                window_title TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                content TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                status TEXT NOT NULL,
                last_active_at TEXT,
                last_left_at TEXT,
                last_greeted_at TEXT
            );

            INSERT OR IGNORE INTO user_state (id, status)
            VALUES (1, 'AWAY');
            """
        )


def log_activity(process_name: str, window_title: str, timestamp: str) -> None:
    norm_ts = to_iso_utc(parse_iso_utc(timestamp))
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO activity_logs (timestamp, process_name, window_title) VALUES (?, ?, ?)",
            (norm_ts, process_name, window_title),
        )
        conn.execute(
            "UPDATE user_state SET status = 'AT_PC', last_active_at = ? WHERE id = 1",
            (norm_ts,),
        )


def set_user_away(timestamp: str) -> None:
    norm_ts = to_iso_utc(parse_iso_utc(timestamp))
    with get_conn() as conn:
        conn.execute(
            "UPDATE user_state SET status = 'AWAY', last_left_at = ? WHERE id = 1",
            (norm_ts,),
        )


def set_user_returned(timestamp: str) -> None:
    norm_ts = to_iso_utc(parse_iso_utc(timestamp))
    with get_conn() as conn:
        conn.execute(
            "UPDATE user_state SET status = 'AT_PC', last_active_at = ? WHERE id = 1",
            (norm_ts,),
        )


def update_last_greeted(timestamp: str) -> None:
    norm_ts = to_iso_utc(parse_iso_utc(timestamp))
    with get_conn() as conn:
        conn.execute(
            "UPDATE user_state SET last_greeted_at = ? WHERE id = 1",
            (norm_ts,),
        )


def get_user_state() -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM user_state WHERE id = 1").fetchone()
        return dict(row) if row else {}


def get_recent_activities(minutes: int = 60, limit: int = 40) -> list[dict[str, Any]]:
    cutoff = to_iso_utc(now_utc() - timedelta(minutes=minutes))
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT timestamp, process_name, window_title
            FROM activity_logs
            WHERE timestamp >= ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (cutoff, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]


def add_memory(content: str, memory_type: str = "short_term", created_at: Optional[str] = None) -> None:
    ts = to_iso_utc(parse_iso_utc(created_at)) if created_at else to_iso_utc()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO memories (created_at, memory_type, content) VALUES (?, ?, ?)",
            (ts, memory_type, content),
        )


def get_latest_short_term_memory(minutes: int = 60) -> Optional[dict[str, Any]]:
    cutoff = to_iso_utc(now_utc() - timedelta(minutes=minutes))
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT created_at, content
            FROM memories
            WHERE memory_type = 'short_term' AND created_at >= ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (cutoff,),
        ).fetchone()
        return dict(row) if row else None