import threading
from datetime import datetime, timedelta
from typing import Any, Optional

from brain import db, llm, time_utils
from brain.process_manager import process_manager
from brain.webui_store import get_active_persona, get_life_config

_life_lock = threading.Lock()


def init_life_db() -> None:
    with db.get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ai_life_state (
                persona_id TEXT PRIMARY KEY,
                activity TEXT NOT NULL,
                mood TEXT NOT NULL,
                thought TEXT NOT NULL DEFAULT '',
                day_period TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ai_life_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                day_period TEXT NOT NULL DEFAULT '',
                activity TEXT NOT NULL,
                mood TEXT NOT NULL,
                diary_note TEXT NOT NULL
            );
            """
        )


def get_life_state(persona_id: str) -> Optional[dict[str, Any]]:
    init_life_db()
    with db.get_conn() as conn:
        row = conn.execute(
            """
            SELECT persona_id, activity, mood, thought, day_period, updated_at
            FROM ai_life_state
            WHERE persona_id = ?
            """,
            (persona_id,),
        ).fetchone()
        return dict(row) if row else None


def get_recent_life_events(
    persona_id: str, limit: int = 5, hours: int = 24
) -> list[dict[str, Any]]:
    init_life_db()
    cutoff = (time_utils.now_local() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, persona_id, created_at, day_period, activity, mood, diary_note
            FROM ai_life_events
            WHERE persona_id = ? AND created_at >= ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (persona_id, cutoff, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]


def clear_life_state(persona_id: Optional[str] = None) -> None:
    init_life_db()
    with _life_lock:
        with db.get_conn() as conn:
            if persona_id:
                conn.execute("DELETE FROM ai_life_state WHERE persona_id = ?", (persona_id,))
                conn.execute("DELETE FROM ai_life_events WHERE persona_id = ?", (persona_id,))
            else:
                conn.execute("DELETE FROM ai_life_state")
                conn.execute("DELETE FROM ai_life_events")


def should_evolve(
    state: Optional[dict[str, Any]], now: datetime, interval_minutes: int
) -> bool:
    if state is None:
        return True
    updated_dt = time_utils.parse_local_str(state.get("updated_at"))
    if updated_dt is None:
        return True
    elapsed_min = max(0.0, (now - updated_dt).total_seconds() / 60.0)
    if elapsed_min >= interval_minutes:
        return True
    current_period = time_utils.get_day_period_zh(now)
    min_period_gap = min(20, max(5, interval_minutes // 3))
    if state.get("day_period") != current_period and elapsed_min >= min_period_gap:
        return True
    return False


def _save_life_update(
    persona_id: str,
    now: datetime,
    update: dict[str, str],
    recent_events: list[dict[str, Any]],
) -> None:
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    day_period = time_utils.get_day_period_zh(now)
    activity = update["activity"]
    mood = update["mood"]
    thought = update.get("thought", "")
    diary_note = update.get("diary_note", "") or activity

    skip_event = False
    if recent_events:
        latest = recent_events[-1]
        latest_dt = time_utils.parse_local_str(latest.get("created_at"))
        if (
            latest.get("diary_note") == diary_note
            and latest_dt is not None
            and (now - latest_dt).total_seconds() < 300
        ):
            skip_event = True

    with db.get_conn() as conn:
        conn.execute(
            """
            INSERT INTO ai_life_state (persona_id, activity, mood, thought, day_period, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(persona_id) DO UPDATE SET
                activity = excluded.activity,
                mood = excluded.mood,
                thought = excluded.thought,
                day_period = excluded.day_period,
                updated_at = excluded.updated_at
            """,
            (persona_id, activity, mood, thought, day_period, now_str),
        )
        if not skip_event:
            conn.execute(
                """
                INSERT INTO ai_life_events (persona_id, created_at, day_period, activity, mood, diary_note)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (persona_id, now_str, day_period, activity, mood, diary_note),
            )


def ensure_life_up_to_date(
    force: bool = False,
    recent_chat: Optional[list[dict[str, Any]]] = None,
    user_state: Optional[dict[str, Any]] = None,
) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    init_life_db()
    persona = get_active_persona()
    persona_id = persona["id"]
    life_cfg = get_life_config()

    with _life_lock:
        state = get_life_state(persona_id)
        events = get_recent_life_events(persona_id, limit=5, hours=24)

        if not force and not life_cfg["enabled"]:
            return state, events

        now = time_utils.now_local()
        if force or should_evolve(state, now, life_cfg["interval_minutes"]):
            if not llm.has_api_key():
                return state, events
            try:
                update = llm.generate_life_update(
                    persona=persona,
                    now=now,
                    prev_state=state,
                    recent_events=events,
                    recent_chat=recent_chat or [],
                    user_state=user_state or {},
                )
                _save_life_update(persona_id, now, update, events)
                process_manager.add_log(
                    "brain",
                    f"[LIFE:{persona.get('name', persona_id)}] {update['activity']}（心情：{update['mood']}）",
                )
                state = get_life_state(persona_id)
                events = get_recent_life_events(persona_id, limit=5, hours=24)
            except Exception as exc:
                process_manager.add_log("brain", f"[LIFE WARN] 生活状态推演失败: {exc}")

        return state, events


def format_life_context_block(
    state: Optional[dict[str, Any]],
    events: list[dict[str, Any]],
    now: datetime,
) -> str:
    if not state and not events:
        return ""

    lines = ["[你自己的生活状态]"]
    if state:
        updated_dt = time_utils.parse_local_str(state.get("updated_at"))
        if updated_dt is not None:
            elapsed = max(0.0, (now - updated_dt).total_seconds())
            age_label = "刚刚" if elapsed < 90 else f"更新于 {time_utils.format_duration_zh(elapsed)}前"
        else:
            age_label = "近期"

        lines.append(f"此刻状态（{age_label}）：{state['activity']}（心情：{state['mood']}）")
        if state.get("thought"):
            lines.append(f"心里刚闪过的念头：{state['thought']}")

    prior_events = list(events)
    if state and prior_events:
        last_ev = prior_events[-1]
        if (
            last_ev.get("activity") == state.get("activity")
            and last_ev.get("created_at") == state.get("updated_at")
        ):
            prior_events = prior_events[:-1]

    if prior_events:
        lines.append("今天早些时候的轨迹：")
        for ev in prior_events[-3:]:
            ev_dt = time_utils.parse_local_str(ev.get("created_at"))
            hhmm = ev_dt.strftime("%H:%M") if ev_dt else ""
            period = ev.get("day_period") or ""
            tag = f"{hhmm} {period}".strip()
            lines.append(f"- [{tag}] {ev['diary_note']}")

    return "\n".join(lines)
