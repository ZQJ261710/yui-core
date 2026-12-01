import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CHAT_DB_PATH = DATA_DIR / "chat_history.db"


def _connect() -> sqlite3.Connection:
    CHAT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CHAT_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_meta(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def init_chat_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'webui',
                created_at TEXT NOT NULL,
                meta TEXT NOT NULL DEFAULT ''
            )
            """
        )
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(chat_messages)").fetchall()
        }
        if "meta" not in cols:
            conn.execute(
                "ALTER TABLE chat_messages ADD COLUMN meta TEXT NOT NULL DEFAULT ''"
            )
        conn.commit()


def add_message(
    role: str,
    content: str,
    source: str = "webui",
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    init_chat_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_dict = meta if isinstance(meta, dict) else {}
    meta_json = json.dumps(meta_dict, ensure_ascii=False) if meta_dict else ""
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO chat_messages (role, content, source, created_at, meta) VALUES (?, ?, ?, ?, ?)",
            (role, content, source, now, meta_json),
        )
        conn.commit()
        msg_id = cur.lastrowid
    return {
        "id": msg_id,
        "role": role,
        "content": content,
        "source": source,
        "created_at": now,
        "meta": meta_dict,
    }


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["meta"] = _parse_meta(data.get("meta"))
    return data


def get_recent_messages(limit: int = 30) -> list[dict[str, Any]]:
    init_chat_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, source, created_at, meta
            FROM chat_messages
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in reversed(rows)]


def get_last_message() -> Optional[dict[str, Any]]:
    init_chat_db()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT id, role, content, source, created_at, meta
            FROM chat_messages
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_messages_after(last_id: int, limit: int = 50) -> list[dict[str, Any]]:
    init_chat_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, source, created_at, meta
            FROM chat_messages
            WHERE id > ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (last_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_messages_after(last_id: int) -> int:
    init_chat_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM chat_messages WHERE id > ?",
            (last_id,),
        ).fetchone()
    return int(row["cnt"]) if row else 0


def clear_messages() -> None:
    init_chat_db()
    with _connect() as conn:
        conn.execute("DELETE FROM chat_messages")
        conn.commit()
