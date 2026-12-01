import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CHAT_DB_PATH = DATA_DIR / "chat_history.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(CHAT_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_chat_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'webui',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def add_message(role: str, content: str, source: str = "webui") -> dict[str, Any]:
    init_chat_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO chat_messages (role, content, source, created_at) VALUES (?, ?, ?, ?)",
            (role, content, source, now),
        )
        conn.commit()
        msg_id = cur.lastrowid
    return {
        "id": msg_id,
        "role": role,
        "content": content,
        "source": source,
        "created_at": now,
    }


def get_recent_messages(limit: int = 30) -> list[dict[str, Any]]:
    init_chat_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, source, created_at
            FROM chat_messages
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def clear_messages() -> None:
    init_chat_db()
    with _connect() as conn:
        conn.execute("DELETE FROM chat_messages")
        conn.commit()