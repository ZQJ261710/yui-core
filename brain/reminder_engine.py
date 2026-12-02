import math
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from brain import chat_store, llm, time_utils
from brain.process_manager import process_manager

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REMINDER_DB_PATH = DATA_DIR / "reminders.db"

_lock = threading.RLock()
_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
_REPEAT_RULES = ("none", "daily", "weekdays", "weekly")


def _connect() -> sqlite3.Connection:
    REMINDER_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(REMINDER_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_reminder_db() -> None:
    with _lock, closing(_connect()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                due_at TEXT NOT NULL,
                repeat_rule TEXT NOT NULL DEFAULT 'none',
                status TEXT NOT NULL DEFAULT 'pending',
                source TEXT NOT NULL DEFAULT 'chat',
                created_at TEXT NOT NULL,
                fired_at TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_reminders_status_due_at ON reminders (status, due_at)"
        )


def parse_due_at(
    due_at: str = "", delay_minutes: float | None = None, now: datetime | None = None
) -> datetime:
    base_now = (now or time_utils.now_local()).replace(tzinfo=None, microsecond=0)
    if delay_minutes is not None:
        try:
            minutes = float(delay_minutes)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("delay_minutes must be finite and in (0, 525600]") from exc
        if not math.isfinite(minutes) or not 0 < minutes <= 525600:
            raise ValueError("delay_minutes must be finite and in (0, 525600]")
        return base_now + timedelta(minutes=minutes)

    raw_due = due_at.strip()
    for fmt in (_TIMESTAMP_FORMAT, "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(raw_due, fmt)
        except ValueError:
            continue
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            due_time = datetime.strptime(raw_due, fmt).time()
        except ValueError:
            continue
        due = datetime.combine(base_now.date(), due_time)
        return due if due > base_now else due + timedelta(days=1)
    raise ValueError("due_at must be a local date and time or a time of day")


def advance_repeat_due(current_due: datetime, repeat_rule: str, now: datetime) -> datetime:
    if repeat_rule not in _REPEAT_RULES[1:]:
        raise ValueError(f"Invalid repeat rule for advancing a reminder: {repeat_rule}")
    interval = timedelta(days=7 if repeat_rule == "weekly" else 1)
    due = current_due + interval
    while due <= now or (repeat_rule == "weekdays" and due.weekday() >= 5):
        due += interval
    return due


def create_reminder(
    title: str,
    due_at: str = "",
    delay_minutes: float | None = None,
    repeat_rule: str = "none",
    note: str = "",
    source: str = "chat",
    now: datetime | None = None,
) -> dict[str, Any]:
    title = title.strip()
    if not title:
        raise ValueError("title must not be empty")
    if repeat_rule not in _REPEAT_RULES:
        raise ValueError(f"Invalid repeat rule: {repeat_rule}")
    base_now = (now or time_utils.now_local()).replace(tzinfo=None, microsecond=0)
    due_str = parse_due_at(due_at, delay_minutes, base_now).strftime(_TIMESTAMP_FORMAT)
    init_reminder_db()
    with _lock, closing(_connect()) as conn, conn:
        cursor = conn.execute(
            """
            INSERT INTO reminders (title, note, due_at, repeat_rule, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (title, note, due_str, repeat_rule, source, base_now.strftime(_TIMESTAMP_FORMAT)),
        )
        row = conn.execute("SELECT * FROM reminders WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return dict(row)


def list_reminders(status: str = "pending", limit: int = 50) -> list[dict[str, Any]]:
    limit = max(1, min(200, limit))
    init_reminder_db()
    with _lock, closing(_connect()) as conn:
        if status == "all":
            rows = conn.execute("SELECT * FROM reminders ORDER BY due_at, id LIMIT ?", (limit,))
        else:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE status = ? ORDER BY due_at, id LIMIT ?",
                (status, limit),
            )
        return [dict(row) for row in rows]


def cancel_reminder(reminder_id: int) -> dict[str, Any]:
    init_reminder_db()
    with _lock, closing(_connect()) as conn, conn:
        cursor = conn.execute(
            "UPDATE reminders SET status = 'cancelled' WHERE id = ?", (reminder_id,)
        )
        if cursor.rowcount == 0:
            raise KeyError(reminder_id)
        row = conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)).fetchone()
        return dict(row)


def delete_reminder(reminder_id: int) -> bool:
    init_reminder_db()
    with _lock, closing(_connect()) as conn, conn:
        cursor = conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
        return cursor.rowcount > 0


def fire_due_reminders(now: datetime | None = None) -> list[dict[str, Any]]:
    base_now = (now or time_utils.now_local()).replace(tzinfo=None, microsecond=0)
    now_str = base_now.strftime(_TIMESTAMP_FORMAT)
    init_reminder_db()
    with _lock, closing(_connect()) as conn, conn:
        # Reserve the write transaction before reading so other processes cannot claim the same rows.
        conn.execute("BEGIN IMMEDIATE")
        rows = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM reminders WHERE status = 'pending' AND due_at <= ? ORDER BY due_at, id",
                (now_str,),
            )
        ]
        for row in rows:
            if row["repeat_rule"] == "none":
                conn.execute(
                    "UPDATE reminders SET status = 'fired', fired_at = ? WHERE id = ?",
                    (now_str, row["id"]),
                )
            else:
                current_due = datetime.strptime(row["due_at"], _TIMESTAMP_FORMAT)
                next_due = advance_repeat_due(current_due, row["repeat_rule"], base_now)
                conn.execute(
                    "UPDATE reminders SET due_at = ?, fired_at = ? WHERE id = ?",
                    (next_due.strftime(_TIMESTAMP_FORMAT), now_str, row["id"]),
                )

    results = []
    for row in rows:
        history = chat_store.get_recent_messages(limit=10)
        text = ""
        try:
            if llm.has_api_key():
                text = llm.generate_reminder_message(row, history).strip()
        except Exception:
            text = ""
        if not text:
            text = f"时间到啦，记得{row['title']}哦～"
        message = chat_store.add_message(
            "assistant",
            text,
            source="reminder",
            meta={
                "reminder_id": row["id"],
                "title": row["title"],
                "due_at": row["due_at"],
                "repeat_rule": row["repeat_rule"],
            },
        )
        process_manager.add_log("brain", f"[REMINDER #{row['id']}] {text}")
        results.append({"reminder": row, "text": text, "message_id": message["id"]})
    return results
