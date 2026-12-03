import re
import sqlite3
import threading
from contextlib import closing
from datetime import date, datetime, timedelta
from typing import Any, Callable

from brain import chat_store, db, emotion_engine, memory_engine, time_utils, webui_store

_bond_lock = threading.RLock()
_letter_thread_lock = threading.Lock()
_letter_generating = False
_TIMESTAMP = "%Y-%m-%d %H:%M:%S"
_DAY_TARGETS = (7, 14, 30, 50, 100, 200, 365, 500, 1000)

def init_bond_db() -> None:
    with _bond_lock, closing(db.get_conn()) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS companion_bond (
                persona_id TEXT PRIMARY KEY, first_met_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                warm_moments_count INTEGER NOT NULL DEFAULT 0, late_night_count INTEGER NOT NULL DEFAULT 0,
                last_ritual_date TEXT NOT NULL DEFAULT '', last_ritual_slot TEXT NOT NULL DEFAULT '',
                last_letter_date TEXT NOT NULL DEFAULT '', last_late_night_date TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS companion_letters (
                id INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT NOT NULL,
                title TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL,
                mood TEXT NOT NULL DEFAULT '', referenced_memories TEXT NOT NULL DEFAULT '',
                trigger_type TEXT NOT NULL DEFAULT 'daily_note', is_read INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS companion_milestones (
                id INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT NOT NULL,
                title TEXT NOT NULL, date_str TEXT NOT NULL, recurring TEXT NOT NULL DEFAULT 'yearly',
                note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS companion_followups (
                memory_id INTEGER PRIMARY KEY, persona_id TEXT NOT NULL, last_followed_at TEXT NOT NULL
            );
        """)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(companion_bond)")}
        if "last_late_night_date" not in columns:
            conn.execute("ALTER TABLE companion_bond ADD COLUMN last_late_night_date TEXT NOT NULL DEFAULT ''")

def _connect() -> sqlite3.Connection:
    init_bond_db()
    return db.get_conn()

def _ensure_bond_row(conn: sqlite3.Connection, persona_id: str, now: datetime) -> sqlite3.Row:
    query = "SELECT * FROM companion_bond WHERE persona_id = ?"
    row = conn.execute(query, (persona_id,)).fetchone()
    if row is not None:
        return row
    first = now.astimezone() if now.tzinfo is None else now
    try:
        with closing(chat_store._connect()) as chat_conn:
            stamp = chat_conn.execute("SELECT MIN(created_at) FROM chat_messages").fetchone()[0]
        first = min(first, time_utils.parse_local_str(stamp) or first)
    except Exception:
        pass
    try:
        sql = "SELECT MIN(created_at) FROM long_term_memories WHERE persona_id = ?"
        stamp = conn.execute(sql, (persona_id,)).fetchone()[0]
        first = min(first, time_utils.parse_local_str(stamp) or first)
    except Exception:
        pass
    insert = "INSERT OR IGNORE INTO companion_bond (persona_id, first_met_at, updated_at) VALUES (?, ?, ?)"
    conn.execute(insert, (persona_id, first.strftime(_TIMESTAMP), now.strftime(_TIMESTAMP)))
    return conn.execute(query, (persona_id,)).fetchone()

def compute_bond_level(score: float) -> tuple[int, str]:
    levels = ((85, 5, "彼此的归处"), (68, 4, "形影相伴"), (48, 3, "心有灵犀"), (28, 2, "渐渐熟稔"))
    for threshold, level, title in levels:
        if score >= threshold:
            return level, title
    return 1, "初遇微光"

def get_bond_summary(persona_id: str, now: datetime | None = None) -> dict[str, Any]:
    now = now or time_utils.now_local()
    with _bond_lock, closing(_connect()) as conn, conn:
        row = _ensure_bond_row(conn, persona_id, now)
        try:
            sql = "SELECT COUNT(*) FROM long_term_memories WHERE persona_id = ? AND status != 'archived'"
            memory_count = conn.execute(sql, (persona_id,)).fetchone()[0]
        except sqlite3.OperationalError:
            memory_count = 0
    first = time_utils.parse_local_str(row["first_met_at"]) or now
    days = max(1, (now.date() - first.date()).days + 1)
    affection = float(emotion_engine.get_emotion_state(persona_id, now=now).get("affection", 60.0))
    warm = row["warm_moments_count"]
    score = affection * 0.45 + min(25.0, days * 1.2) + min(20.0, warm * 1.0) + min(10.0, memory_count * 0.4)
    score = round(min(100.0, max(0.0, score)), 1)
    level, title = compute_bond_level(score)
    upcoming = get_upcoming_milestones(persona_id, within_days=30, now=now)
    target = next((target for target in _DAY_TARGETS if target > days), None)
    milestone = None
    if upcoming:
        milestone = dict(upcoming[0], kind="custom")
    elif target is not None:
        milestone = {"title": f"相伴第 {target} 天", "days_until": target - days,
                     "is_today": False, "kind": "companion_days"}
    return {
        "persona_id": persona_id, "first_met_at": row["first_met_at"], "companion_days": days,
        "warm_moments_count": warm, "late_night_count": row["late_night_count"],
        "affection": affection, "memory_count": memory_count, "bond_score": score,
        "bond_level": level, "bond_title": title, "unread_letters": get_unread_letter_count(persona_id),
        "last_letter_date": row["last_letter_date"], "last_ritual_date": row["last_ritual_date"],
        "last_ritual_slot": row["last_ritual_slot"], "next_milestone": milestone,
    }

def record_chat_interaction(
    persona_id: str, user_text: str, user_mood: dict[str, Any] | None = None, now: datetime | None = None,
) -> dict[str, Any]:
    now = now or time_utils.now_local()
    mood = user_mood or {}
    warm = bool(mood.get("needs_care")) or mood.get("mood") in (
        "vulnerable", "tired", "missing", "affectionate", "happy",
    ) or len((user_text or "").strip()) >= 30
    today = now.date().isoformat()
    with _bond_lock, closing(_connect()) as conn, conn:
        _ensure_bond_row(conn, persona_id, now)
        conn.execute(
            """UPDATE companion_bond SET warm_moments_count = warm_moments_count + ?,
               late_night_count = late_night_count + (? AND last_late_night_date != ?),
               last_late_night_date = CASE WHEN ? THEN ? ELSE last_late_night_date END,
               updated_at = ? WHERE persona_id = ?""",
            (warm, now.hour < 5, today, now.hour < 5, today, now.strftime(_TIMESTAMP), persona_id),
        )
    return get_bond_summary(persona_id, now=now)

def list_letters(persona_id: str, limit: int = 30) -> list[dict[str, Any]]:
    with closing(_connect()) as conn:
        sql = "SELECT * FROM companion_letters WHERE persona_id = ? ORDER BY id DESC LIMIT ?"
        return [dict(row) for row in conn.execute(sql, (persona_id, limit))]

def get_unread_letter_count(persona_id: str) -> int:
    with closing(_connect()) as conn:
        sql = "SELECT COUNT(*) FROM companion_letters WHERE persona_id = ? AND is_read = 0"
        return conn.execute(sql, (persona_id,)).fetchone()[0]

def add_letter(
    persona_id: str, title: str, content: str, *, mood: str = "", trigger_type: str = "daily_note",
    referenced_memories: str = "", now: datetime | None = None,
) -> dict[str, Any]:
    now = now or time_utils.now_local()
    stamp = now.strftime(_TIMESTAMP)
    with _bond_lock, closing(_connect()) as conn, conn:
        _ensure_bond_row(conn, persona_id, now)
        row = conn.execute(
            """INSERT INTO companion_letters
               (persona_id, title, content, mood, trigger_type, referenced_memories, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING *""",
            (persona_id, title, content, mood, trigger_type, referenced_memories, stamp),
        ).fetchone()
        sql = "UPDATE companion_bond SET last_letter_date = ?, updated_at = ? WHERE persona_id = ?"
        conn.execute(sql, (now.date().isoformat(), stamp, persona_id))
        return dict(row)

def mark_letter_read(letter_id: int) -> dict[str, Any] | None:
    with _bond_lock, closing(_connect()) as conn, conn:
        sql = "UPDATE companion_letters SET is_read = 1 WHERE id = ? RETURNING *"
        row = conn.execute(sql, (letter_id,)).fetchone()
        return dict(row) if row is not None else None

def delete_letter(letter_id: int) -> bool:
    with _bond_lock, closing(_connect()) as conn, conn:
        return conn.execute("DELETE FROM companion_letters WHERE id = ?", (letter_id,)).rowcount > 0

def generate_and_save_letter(
    persona: dict[str, Any], *, trigger_type: str = "manual", now: datetime | None = None,
) -> dict[str, Any]:
    from brain import llm

    now = now or time_utils.now_local()
    persona = persona or webui_store.get_active_persona()
    persona_id = persona["id"]
    result = llm.generate_bond_letter(
        persona=persona, bond_summary=get_bond_summary(persona_id, now), trigger_type=trigger_type,
    )
    return add_letter(persona_id, result["title"], result["content"], mood=result.get("mood", ""),
                      trigger_type=trigger_type, referenced_memories=result.get("referenced_memories", ""), now=now)

def _chat_count(day: date | None = None) -> int:
    try:
        with closing(chat_store._connect()) as conn:
            if day is None:
                return conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0]
            sql = "SELECT COUNT(*) FROM chat_messages WHERE created_at >= ? AND created_at < ?"
            return conn.execute(sql, (day.isoformat(), (day + timedelta(days=1)).isoformat())).fetchone()[0]
    except sqlite3.OperationalError:
        return 0

def maybe_schedule_auto_letter(
    persona: dict[str, Any], *, user_mood: dict[str, Any] | None = None,
    on_created: Callable[[dict[str, Any]], None] | None = None, now: datetime | None = None,
) -> bool:
    global _letter_generating
    now = now or time_utils.now_local()
    persona = persona or webui_store.get_active_persona()
    today = now.date()
    with _letter_thread_lock:
        if _letter_generating:
            return False
        summary = get_bond_summary(persona["id"], now)
        if summary["last_letter_date"] == today.isoformat():
            return False
        if (user_mood or {}).get("mood") in ("vulnerable", "sad"):
            trigger = "comfort_aftercare"
        elif summary["companion_days"] in _DAY_TARGETS or get_upcoming_milestones(persona["id"], 0, now):
            trigger = "milestone"
        elif (now.hour >= 21 or now.hour < 2) and _chat_count(today) >= 4:
            trigger = "daily_note"
        else:
            return False

        def generate() -> None:
            global _letter_generating
            try:
                letter = generate_and_save_letter(persona, trigger_type=trigger, now=now)
                if on_created is not None:
                    on_created(letter)
            finally:
                with _letter_thread_lock:
                    _letter_generating = False

        _letter_generating = True
        try:
            threading.Thread(target=generate, daemon=True).start()
        except Exception:
            _letter_generating = False
            raise
        return True

def _next_anniversary(month: int, day: int, start: date) -> date | None:
    for year in range(start.year, date.max.year + 1):
        try:
            occurrence = date(year, month, day)
        except ValueError:
            continue  # February 29 only occurs in leap years.
        if occurrence >= start:
            return occurrence
    return None

def add_milestone(
    persona_id: str, title: str, date_str: str, *, recurring: str = "yearly",
    note: str = "", now: datetime | None = None,
) -> dict[str, Any]:
    now = now or time_utils.now_local()
    title, date_str = title.strip(), date_str.strip()
    if not title or recurring not in ("yearly", "once"):
        raise ValueError("A title and yearly or once recurrence are required")
    if not re.fullmatch(r"(?:[0-9]{4}-)?[0-9]{2}-[0-9]{2}", date_str):
        raise ValueError("Use a YYYY-MM-DD or MM-DD date")
    date.fromisoformat(date_str if len(date_str) == 10 else f"2000-{date_str}")
    with _bond_lock, closing(_connect()) as conn, conn:
        return dict(conn.execute(
            """INSERT INTO companion_milestones (persona_id, title, date_str, recurring, note, created_at)
               VALUES (?, ?, ?, ?, ?, ?) RETURNING *""",
            (persona_id, title, date_str, recurring, note, now.strftime(_TIMESTAMP)),
        ).fetchone())

def list_milestones(persona_id: str, now: datetime | None = None) -> list[dict[str, Any]]:
    today = (now or time_utils.now_local()).date()
    with closing(_connect()) as conn:
        sql = "SELECT * FROM companion_milestones WHERE persona_id = ? ORDER BY id"
        items = [dict(row) for row in conn.execute(sql, (persona_id,))]
    for item in items:
        raw = item["date_str"]
        when = date.fromisoformat(raw if len(raw) == 10 else f"2000-{raw}")
        if item["recurring"] == "yearly":
            when = _next_anniversary(when.month, when.day, today)
        elif len(raw) == 5:
            created = date.fromisoformat(item["created_at"][:10])
            when = _next_anniversary(when.month, when.day, created)
        item.update(days_until=(when - today).days if when else None, is_today=when == today)
    return items

def delete_milestone(milestone_id: int) -> bool:
    with _bond_lock, closing(_connect()) as conn, conn:
        return conn.execute("DELETE FROM companion_milestones WHERE id = ?", (milestone_id,)).rowcount > 0

def get_upcoming_milestones(
    persona_id: str, within_days: int = 3, now: datetime | None = None,
) -> list[dict[str, Any]]:
    upcoming = [item for item in list_milestones(persona_id, now)
                if item["days_until"] is not None and 0 <= item["days_until"] <= within_days]
    return sorted(upcoming, key=lambda item: item["days_until"])

def check_daily_ritual_slot(persona_id: str, now: datetime | None = None) -> dict[str, Any] | None:
    now = now or time_utils.now_local()
    if not _chat_count():
        return None
    milestones = get_upcoming_milestones(persona_id, 0, now)
    minute = now.hour * 60 + now.minute
    if milestones:
        slot = "milestone"
    elif 420 <= minute <= 630:
        slot = "morning"
    elif minute >= 1350 or minute <= 30:
        slot = "evening"
    else:
        return None
    today = now.date().isoformat()
    with _bond_lock, closing(_connect()) as conn, conn:
        row = _ensure_bond_row(conn, persona_id, now)
        if (row["last_ritual_date"], row["last_ritual_slot"]) == (today, slot):
            return None
    return {"slot": slot, "date": today, "milestone": milestones[0] if milestones else None}

def mark_ritual_sent(persona_id: str, slot: str, now: datetime | None = None) -> None:
    now = now or time_utils.now_local()
    with _bond_lock, closing(_connect()) as conn, conn:
        _ensure_bond_row(conn, persona_id, now)
        sql = "UPDATE companion_bond SET last_ritual_date = ?, last_ritual_slot = ?, updated_at = ? WHERE persona_id = ?"
        conn.execute(sql, (now.date().isoformat(), slot, now.strftime(_TIMESTAMP), persona_id))

def pick_care_followup_candidate(
    persona_id: str, *, share_across_personas: bool = False,
    recent_history: list[dict[str, Any]] | None = None, now: datetime | None = None,
) -> dict[str, Any] | None:
    now = (now or time_utils.now_local()).astimezone()
    history = chat_store.get_recent_messages(8) if recent_history is None else recent_history[-8:]
    recent_text = "\n".join(str(message.get("content") or "") for message in history).casefold()
    with closing(_connect()) as conn:
        followed = {row["memory_id"]: time_utils.parse_local_str(row["last_followed_at"])
                    for row in conn.execute("SELECT memory_id, last_followed_at FROM companion_followups")}
    candidates: list[dict[str, Any]] = []
    for item in memory_engine.list_memories(persona_id, share_across_personas=share_across_personas, now=now):
        if item["status"] not in ("active", "pinned") or item["category"] not in ("promise", "event"):
            continue
        created = time_utils.parse_local_str(item["created_at"])
        last_followed = followed.get(item["id"])
        if created is None or now - created < timedelta(hours=4):
            continue
        if last_followed is not None and now - last_followed < timedelta(hours=36):
            continue
        mentions = [item["content"], *item["keywords_list"]]
        if any(term and term.casefold() in recent_text for term in mentions):
            continue
        candidates.append(item)
    return max(candidates, key=lambda item: (item["status"] == "pinned", item["importance"], item["id"]), default=None)

def mark_memory_followed_up(persona_id: str, memory_id: int, now: datetime | None = None) -> None:
    now = now or time_utils.now_local()
    with _bond_lock, closing(_connect()) as conn, conn:
        conn.execute("""
            INSERT INTO companion_followups (memory_id, persona_id, last_followed_at) VALUES (?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
                persona_id = excluded.persona_id, last_followed_at = excluded.last_followed_at
        """, (memory_id, persona_id, now.strftime(_TIMESTAMP)))

def format_bond_context_block(persona_id: str, now: datetime | None = None) -> str:
    summary = get_bond_summary(persona_id, now)
    lines = ["【羁绊与相伴】", f"已相伴 {summary['companion_days']} 天，羁绊：{summary['bond_title']}。"]
    milestone = summary["next_milestone"]
    if milestone:
        when = "今天" if milestone["is_today"] else f"还有 {milestone['days_until']} 天"
        lines.append(f"{milestone['title']}（{when}）。")
    letters = list_letters(persona_id, limit=1)
    if letters:
        lines.append(f"最近的来信：《{letters[0]['title']}》。")
    return "\n".join(lines)
