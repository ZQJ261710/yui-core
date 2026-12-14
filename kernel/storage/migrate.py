"""Idempotent read-only migration from v1 SQLite/JSON storage to v2 yui_kernel.db."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

from kernel import time_utils
from kernel.config import PROJECT_ROOT
from kernel.storage.database import KernelDatabase

MIGRATION_VERSION = 1001
MIGRATION_NAME = "v1_legacy_import"

_CHANNEL_MAP = {
    "discord": "discord",
    "live2d": "live2d",
    "live2d_voice": "live2d",
    "webui": "web",
    "voice_web": "web",
    "ptt": "desktop",
}


def _open_readonly_sqlite(path: Path) -> Optional[sqlite3.Connection]:
    if not path.is_file():
        return None
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _safe_json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _map_legacy_channel(source: str) -> str:
    clean = (source or "").strip().lower()
    if clean in _CHANNEL_MAP:
        return _CHANNEL_MAP[clean]
    if clean in {"proactive", "screen_watch", "reminder", "voice_greet"}:
        return "system"
    return clean or "web"


def _already_migrated(db: KernelDatabase) -> bool:
    if not db.db_path.is_file():
        return False
    conn = _open_readonly_sqlite(db.db_path)
    if conn is None:
        return False
    try:
        if not _table_exists(conn, "schema_migrations"):
            return False
        row = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?", (MIGRATION_NAME,)
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def _load_legacy_config(legacy_dir: Path) -> dict[str, Any]:
    cfg_path = legacy_dir / "webui_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _safe_profile_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for section in ("life", "memory", "proactive", "smart_voice", "companion_fx"):
        if isinstance(cfg.get(section), dict):
            safe[section] = cfg[section]
    if isinstance(cfg.get("weather"), dict):
        safe["weather"] = {
            "enabled": bool(cfg["weather"].get("enabled", True)),
            "city": str(cfg["weather"].get("city") or ""),
        }
    return safe


def _collect_usage_entries(legacy_dir: Path) -> list[dict[str, Any]]:
    usage_root = legacy_dir / "token_usage"
    if not usage_root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(usage_root.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9].json")):
        try:
            year = path.parents[1].name
            month = path.parent.name
            day = path.stem
            usage_date = f"{year}-{month}-{day}"
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        by_model = data.get("by_model")
        if isinstance(by_model, dict) and by_model:
            for model, counts in sorted(by_model.items()):
                if not isinstance(counts, dict):
                    continue
                req = max(1, int(counts.get("requests") or 0))
                p_tok = max(0, int(counts.get("prompt_tokens") or 0))
                c_tok = max(0, int(counts.get("completion_tokens") or 0))
                ca_tok = max(0, int(counts.get("cached_tokens") or 0))
                t_tok = max(0, int(counts.get("total_tokens") or (p_tok + c_tok)))
                entries.append(
                    {
                        "model": str(model),
                        "requests": req,
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "cached_tokens": ca_tok,
                        "total_tokens": t_tok,
                        "usage_date": usage_date,
                    }
                )
        elif int(data.get("requests") or 0) > 0:
            p_tok = max(0, int(data.get("prompt_tokens") or 0))
            c_tok = max(0, int(data.get("completion_tokens") or 0))
            ca_tok = max(0, int(data.get("cached_tokens") or 0))
            t_tok = max(0, int(data.get("total_tokens") or (p_tok + c_tok)))
            entries.append(
                {
                    "model": "unknown",
                    "requests": max(1, int(data.get("requests") or 1)),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "cached_tokens": ca_tok,
                    "total_tokens": t_tok,
                    "usage_date": usage_date,
                }
            )
    return entries


def migrate_v1_to_v2(
    legacy_data_dir: Path,
    target_db_path: Path,
    *,
    default_user_id: str = "owner",
    default_persona_id: str = "persona_e6ed39b6",
    default_timezone: str = "Europe/Madrid",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Read v1 SQLite/JSON files read-only and import them idempotently into v2 SQLite."""
    legacy_dir = Path(legacy_data_dir)
    target_path = Path(target_db_path)
    target_db = KernelDatabase(target_path)

    if _already_migrated(target_db):
        return {
            "ok": True,
            "skipped": True,
            "reason": "already_migrated",
            "dry_run": dry_run,
            "counts": {},
        }

    cfg = _load_legacy_config(legacy_dir)
    active_persona_id = str(cfg.get("active_persona_id") or default_persona_id).strip() or default_persona_id
    personas_raw = cfg.get("personas") if isinstance(cfg.get("personas"), list) else []
    usage_entries = _collect_usage_entries(legacy_dir)

    yui_conn = _open_readonly_sqlite(legacy_dir / "yui.db")
    chat_conn = _open_readonly_sqlite(legacy_dir / "chat_history.db")
    rem_conn = _open_readonly_sqlite(legacy_dir / "reminders.db")

    counts: dict[str, int] = {
        "personas": 0,
        "user_profiles": 0,
        "user_presence": 0,
        "chat_messages": 0,
        "long_term_memories": 0,
        "short_term_memories": 0,
        "memory_meta": 0,
        "ai_emotion_state": 0,
        "ai_life_state": 0,
        "ai_life_events": 0,
        "companion_bond": 0,
        "companion_letters": 0,
        "companion_milestones": 0,
        "companion_followups": 0,
        "cyber_mind_state": 0,
        "cyber_impressions": 0,
        "cyber_discoveries": 0,
        "cyber_journal": 0,
        "cyber_stream": 0,
        "reminders": 0,
        "activity_events": 0,
        "devices": 0,
        "tool_approvals": 0,
        "usage_records": 0,
    }

    try:
        if dry_run:
            counts["personas"] = sum(
                1 for p in personas_raw if isinstance(p, dict) and str(p.get("id") or "").strip()
            )
            counts["user_profiles"] = 1
            counts["usage_records"] = len(usage_entries)
            if chat_conn and _table_exists(chat_conn, "chat_messages"):
                counts["chat_messages"] = chat_conn.execute(
                    "SELECT COUNT(*) FROM chat_messages"
                ).fetchone()[0]
            if rem_conn and _table_exists(rem_conn, "reminders"):
                counts["reminders"] = rem_conn.execute(
                    "SELECT COUNT(*) FROM reminders"
                ).fetchone()[0]
            if yui_conn:
                table_map = {
                    "user_state": "user_presence",
                    "activity_logs": "activity_events",
                    "memories": "short_term_memories",
                    "long_term_memories": "long_term_memories",
                    "memory_meta": "memory_meta",
                    "ai_emotion_state": "ai_emotion_state",
                    "ai_life_state": "ai_life_state",
                    "ai_life_events": "ai_life_events",
                    "companion_bond": "companion_bond",
                    "companion_letters": "companion_letters",
                    "companion_milestones": "companion_milestones",
                    "companion_followups": "companion_followups",
                    "cyber_mind_state": "cyber_mind_state",
                    "cyber_impressions": "cyber_impressions",
                    "cyber_discoveries": "cyber_discoveries",
                    "cyber_journal": "cyber_journal",
                    "cyber_stream": "cyber_stream",
                    "devices": "devices",
                    "agent_actions": "tool_approvals",
                }
                for src_tbl, dst_key in table_map.items():
                    if _table_exists(yui_conn, src_tbl):
                        counts[dst_key] = yui_conn.execute(
                            f"SELECT COUNT(*) FROM [{src_tbl}]"
                        ).fetchone()[0]
            return {
                "ok": True,
                "skipped": False,
                "dry_run": True,
                "default_user_id": default_user_id,
                "active_persona_id": active_persona_id,
                "counts": counts,
            }

        target_db.init_schema()
        now_iso = time_utils.to_iso_utc()
        with closing(target_db.connect()) as dst, dst:
            # Double check inside transaction
            already = dst.execute(
                "SELECT 1 FROM schema_migrations WHERE name = ?", (MIGRATION_NAME,)
            ).fetchone()
            if already is not None:
                return {
                    "ok": True,
                    "skipped": True,
                    "reason": "already_migrated",
                    "dry_run": False,
                    "counts": {},
                }

            # 1. Personas & user_profiles from webui_config.json
            for p in personas_raw:
                if not isinstance(p, dict):
                    continue
                pid = str(p.get("id") or "").strip()
                if not pid:
                    continue
                mode = p.get("existence_mode")
                if mode not in {"digital_ai", "human_companion"}:
                    mode = "digital_ai"
                dst.execute(
                    """
                    INSERT OR IGNORE INTO personas (
                        id, name, description, system_prompt, life_profile,
                        existence_mode, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        str(p.get("name") or pid),
                        str(p.get("description") or ""),
                        str(p.get("system_prompt") or ""),
                        str(p.get("life_profile") or ""),
                        mode,
                        now_iso,
                        now_iso,
                    ),
                )
                counts["personas"] += 1

            weather_cfg = cfg.get("weather") if isinstance(cfg.get("weather"), dict) else {}
            sw_cfg = (
                cfg.get("probe", {}).get("screen_watch")
                if isinstance(cfg.get("probe"), dict)
                and isinstance(cfg["probe"].get("screen_watch"), dict)
                else {}
            )
            proactive_cfg = cfg.get("proactive") if isinstance(cfg.get("proactive"), dict) else {}
            mem_cfg = cfg.get("memory") if isinstance(cfg.get("memory"), dict) else {}
            dst.execute(
                """
                INSERT OR IGNORE INTO user_profiles (
                    user_id, active_persona_id, timezone, city, sleep_mode,
                    proactive_enabled, memory_enabled, settings_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    default_user_id,
                    active_persona_id,
                    default_timezone,
                    str(weather_cfg.get("city") or ""),
                    int(bool(sw_cfg.get("sleep_mode", False))),
                    int(bool(proactive_cfg.get("enabled", True))),
                    int(bool(mem_cfg.get("enabled", True))),
                    json.dumps(_safe_profile_settings(cfg), ensure_ascii=False),
                    now_iso,
                    now_iso,
                ),
            )
            counts["user_profiles"] = 1

            # 2. chat_history.db -> chat_messages (preserve IDs for memory_meta cursor!)
            if chat_conn and _table_exists(chat_conn, "chat_messages"):
                rows = chat_conn.execute("SELECT * FROM chat_messages ORDER BY id").fetchall()
                for row in rows:
                    r = dict(row)
                    meta = _safe_json_obj(r.get("meta"))
                    legacy_source = str(r.get("source") or "webui")
                    channel = _map_legacy_channel(legacy_source)
                    meta.setdefault("legacy_source", legacy_source)
                    action = meta.get("action") if isinstance(meta.get("action"), str) else ""
                    dst.execute(
                        """
                        INSERT OR IGNORE INTO chat_messages (
                            id, user_id, persona_id, channel, role, content, action, meta_json, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(r["id"]),
                            default_user_id,
                            active_persona_id,
                            channel,
                            str(r["role"]),
                            str(r["content"]),
                            action,
                            json.dumps(meta, ensure_ascii=False),
                            str(r["created_at"]),
                        ),
                    )
                    counts["chat_messages"] += 1

            # 3. reminders.db -> reminders (preserve IDs)
            if rem_conn and _table_exists(rem_conn, "reminders"):
                rows = rem_conn.execute("SELECT * FROM reminders ORDER BY id").fetchall()
                for row in rows:
                    r = dict(row)
                    dst.execute(
                        """
                        INSERT OR IGNORE INTO reminders (
                            id, user_id, channel, title, note, due_at, repeat_rule,
                            status, source, created_at, fired_at
                        )
                        VALUES (?, ?, 'all', ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(r["id"]),
                            default_user_id,
                            str(r["title"]),
                            str(r.get("note") or ""),
                            str(r["due_at"]),
                            str(r.get("repeat_rule") or "none"),
                            str(r.get("status") or "pending"),
                            str(r.get("source") or "chat"),
                            str(r["created_at"]),
                            str(r.get("fired_at") or ""),
                        ),
                    )
                    counts["reminders"] += 1

            # 4. yui.db -> unified v2 tables
            if yui_conn:
                if _table_exists(yui_conn, "user_state"):
                    for row in yui_conn.execute("SELECT * FROM user_state").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO user_presence (
                                user_id, status, last_active_at, last_left_at, last_greeted_at, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                default_user_id,
                                str(r.get("status") or "AWAY"),
                                str(r.get("last_active_at") or ""),
                                str(r.get("last_left_at") or ""),
                                str(r.get("last_greeted_at") or ""),
                                str(r.get("last_active_at") or r.get("last_left_at") or now_iso),
                            ),
                        )
                        counts["user_presence"] += 1

                if _table_exists(yui_conn, "activity_logs"):
                    for row in yui_conn.execute("SELECT * FROM activity_logs ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO activity_events (
                                id, user_id, channel, device_id, event_type,
                                process_name, window_title, payload_json, timestamp
                            )
                            VALUES (?, ?, 'windows_probe', '', 'window_heartbeat', ?, ?, '{}', ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["process_name"]),
                                str(r["window_title"]),
                                str(r["timestamp"]),
                            ),
                        )
                        counts["activity_events"] += 1

                if _table_exists(yui_conn, "memories"):
                    for row in yui_conn.execute("SELECT * FROM memories ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO short_term_memories (
                                id, user_id, memory_type, content, created_at
                            )
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r.get("memory_type") or "short_term"),
                                str(r["content"]),
                                str(r["created_at"]),
                            ),
                        )
                        counts["short_term_memories"] += 1

                if _table_exists(yui_conn, "long_term_memories"):
                    for row in yui_conn.execute("SELECT * FROM long_term_memories ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO long_term_memories (
                                id, user_id, persona_id, category, content, source_excerpt,
                                keywords, importance, strength, access_count, status,
                                created_at, updated_at, last_accessed_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["persona_id"]),
                                str(r.get("category") or "fact"),
                                str(r["content"]),
                                str(r.get("source_excerpt") or ""),
                                str(r.get("keywords") or ""),
                                float(r.get("importance", 0.6)),
                                float(r.get("strength", 1.0)),
                                int(r.get("access_count", 0)),
                                str(r.get("status") or "active"),
                                str(r["created_at"]),
                                str(r["updated_at"]),
                                str(r["last_accessed_at"]),
                            ),
                        )
                        counts["long_term_memories"] += 1

                if _table_exists(yui_conn, "memory_meta"):
                    for row in yui_conn.execute("SELECT * FROM memory_meta").fetchall():
                        r = dict(row)
                        dst.execute(
                            "INSERT OR IGNORE INTO memory_meta (user_id, key, value) VALUES (?, ?, ?)",
                            (default_user_id, str(r["key"]), str(r["value"])),
                        )
                        counts["memory_meta"] += 1

                if _table_exists(yui_conn, "ai_emotion_state"):
                    for row in yui_conn.execute("SELECT * FROM ai_emotion_state").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO ai_emotion_state (
                                user_id, persona_id, energy, mood_score, annoyance,
                                loneliness, affection, last_reason, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                default_user_id,
                                str(r["persona_id"]),
                                float(r["energy"]),
                                float(r["mood_score"]),
                                float(r["annoyance"]),
                                float(r["loneliness"]),
                                float(r["affection"]),
                                str(r.get("last_reason") or ""),
                                str(r["updated_at"]),
                            ),
                        )
                        counts["ai_emotion_state"] += 1

                if _table_exists(yui_conn, "ai_life_state"):
                    for row in yui_conn.execute("SELECT * FROM ai_life_state").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO ai_life_state (
                                user_id, persona_id, activity, mood, thought, day_period, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["activity"]),
                                str(r["mood"]),
                                str(r.get("thought") or ""),
                                str(r.get("day_period") or ""),
                                str(r["updated_at"]),
                            ),
                        )
                        counts["ai_life_state"] += 1

                if _table_exists(yui_conn, "ai_life_events"):
                    for row in yui_conn.execute("SELECT * FROM ai_life_events ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO ai_life_events (
                                id, user_id, persona_id, created_at, day_period, activity, mood, diary_note
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["created_at"]),
                                str(r.get("day_period") or ""),
                                str(r["activity"]),
                                str(r["mood"]),
                                str(r["diary_note"]),
                            ),
                        )
                        counts["ai_life_events"] += 1

                if _table_exists(yui_conn, "companion_bond"):
                    for row in yui_conn.execute("SELECT * FROM companion_bond").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO companion_bond (
                                user_id, persona_id, first_met_at, updated_at,
                                warm_moments_count, late_night_count, last_ritual_date,
                                last_ritual_slot, last_letter_date, last_late_night_date
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["first_met_at"]),
                                str(r["updated_at"]),
                                int(r.get("warm_moments_count", 0)),
                                int(r.get("late_night_count", 0)),
                                str(r.get("last_ritual_date") or ""),
                                str(r.get("last_ritual_slot") or ""),
                                str(r.get("last_letter_date") or ""),
                                str(r.get("last_late_night_date") or ""),
                            ),
                        )
                        counts["companion_bond"] += 1

                if _table_exists(yui_conn, "companion_letters"):
                    for row in yui_conn.execute("SELECT * FROM companion_letters ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO companion_letters (
                                id, user_id, persona_id, title, content, created_at,
                                mood, referenced_memories, trigger_type, is_read
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["title"]),
                                str(r["content"]),
                                str(r["created_at"]),
                                str(r.get("mood") or ""),
                                str(r.get("referenced_memories") or ""),
                                str(r.get("trigger_type") or "daily_note"),
                                int(r.get("is_read", 0)),
                            ),
                        )
                        counts["companion_letters"] += 1

                if _table_exists(yui_conn, "companion_milestones"):
                    for row in yui_conn.execute("SELECT * FROM companion_milestones ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO companion_milestones (
                                id, user_id, persona_id, title, date_str, recurring, note, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["title"]),
                                str(r["date_str"]),
                                str(r.get("recurring") or "yearly"),
                                str(r.get("note") or ""),
                                str(r["created_at"]),
                            ),
                        )
                        counts["companion_milestones"] += 1

                if _table_exists(yui_conn, "companion_followups"):
                    for row in yui_conn.execute("SELECT * FROM companion_followups").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO companion_followups (
                                user_id, memory_id, persona_id, last_followed_at
                            )
                            VALUES (?, ?, ?, ?)
                            """,
                            (
                                default_user_id,
                                int(r["memory_id"]),
                                str(r["persona_id"]),
                                str(r["last_followed_at"]),
                            ),
                        )
                        counts["companion_followups"] += 1

                if _table_exists(yui_conn, "cyber_mind_state"):
                    for row in yui_conn.execute("SELECT * FROM cyber_mind_state").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO cyber_mind_state (
                                user_id, persona_id, inner_feeling, user_subtext, attention_focus,
                                curiosity_seed, current_room, energy_sense, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                default_user_id,
                                str(r["persona_id"]),
                                str(r.get("inner_feeling") or ""),
                                str(r.get("user_subtext") or ""),
                                str(r.get("attention_focus") or ""),
                                str(r.get("curiosity_seed") or ""),
                                str(r.get("current_room") or ""),
                                str(r.get("energy_sense") or ""),
                                str(r["updated_at"]),
                            ),
                        )
                        counts["cyber_mind_state"] += 1

                if _table_exists(yui_conn, "cyber_impressions"):
                    for row in yui_conn.execute("SELECT * FROM cyber_impressions ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO cyber_impressions (
                                id, user_id, persona_id, content, category, confidence, created_at, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["content"]),
                                str(r.get("category") or "habit"),
                                float(r.get("confidence", 0.75)),
                                str(r["created_at"]),
                                str(r["updated_at"]),
                            ),
                        )
                        counts["cyber_impressions"] += 1

                if _table_exists(yui_conn, "cyber_discoveries"):
                    for row in yui_conn.execute("SELECT * FROM cyber_discoveries ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO cyber_discoveries (
                                id, user_id, persona_id, topic, query, title, summary,
                                source_url, thought, shared, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["topic"]),
                                str(r["query"]),
                                str(r["title"]),
                                str(r["summary"]),
                                str(r.get("source_url") or ""),
                                str(r.get("thought") or ""),
                                int(r.get("shared", 0)),
                                str(r["created_at"]),
                            ),
                        )
                        counts["cyber_discoveries"] += 1

                if _table_exists(yui_conn, "cyber_journal"):
                    for row in yui_conn.execute("SELECT * FROM cyber_journal ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO cyber_journal (
                                id, user_id, persona_id, entry_date, title, content, mood, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["entry_date"]),
                                str(r["title"]),
                                str(r["content"]),
                                str(r.get("mood") or ""),
                                str(r["created_at"]),
                            ),
                        )
                        counts["cyber_journal"] += 1

                if _table_exists(yui_conn, "cyber_stream"):
                    for row in yui_conn.execute("SELECT * FROM cyber_stream ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO cyber_stream (
                                id, user_id, persona_id, kind, text, meta_json, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                str(r["persona_id"]),
                                str(r["kind"]),
                                str(r["text"]),
                                str(r.get("meta_json") or "{}"),
                                str(r["created_at"]),
                            ),
                        )
                        counts["cyber_stream"] += 1

                if _table_exists(yui_conn, "devices"):
                    for row in yui_conn.execute("SELECT * FROM devices").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO devices (
                                user_id, device_id, name, device_type, platform, status,
                                current_app, window_title, battery_pct, charging, network,
                                location_hint, capabilities_json, meta_json, last_seen, created_at, revoked
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                default_user_id,
                                str(r["device_id"]),
                                str(r["name"]),
                                str(r["device_type"]),
                                str(r.get("platform") or ""),
                                str(r.get("status") or "active"),
                                str(r.get("current_app") or ""),
                                str(r.get("window_title") or ""),
                                r.get("battery_pct"),
                                r.get("charging"),
                                str(r.get("network") or ""),
                                str(r.get("location_hint") or ""),
                                str(r.get("capabilities") or "[]"),
                                str(r.get("meta") or "{}"),
                                str(r["last_seen"]),
                                str(r["created_at"]),
                                int(r.get("revoked") or 0),
                            ),
                        )
                        counts["devices"] += 1

                if _table_exists(yui_conn, "agent_actions"):
                    for row in yui_conn.execute("SELECT * FROM agent_actions ORDER BY id").fetchall():
                        r = dict(row)
                        dst.execute(
                            """
                            INSERT OR IGNORE INTO tool_approvals (
                                id, user_id, channel, tool_name, target_device_id, risk,
                                summary, args_json, status, result_json, created_at, updated_at
                            )
                            VALUES (?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(r["id"]),
                                default_user_id,
                                _map_legacy_channel(str(r.get("source") or "webui")),
                                str(r["tool_name"]),
                                str(r.get("risk") or "confirm"),
                                str(r["summary"]),
                                str(r.get("args_json") or "{}"),
                                str(r["status"]),
                                str(r.get("result_json") or ""),
                                str(r["created_at"]),
                                str(r["updated_at"]),
                            ),
                        )
                        counts["tool_approvals"] += 1

            # 5. token_usage/YYYY/MM/DD.json -> usage_records
            for entry in usage_entries:
                dst.execute(
                    """
                    INSERT INTO usage_records (
                        user_id, channel, source, model, is_background, requests,
                        prompt_tokens, completion_tokens, cached_tokens, total_tokens,
                        usage_date, created_at
                    )
                    VALUES (?, 'legacy', 'legacy_daily', ?, 0, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        default_user_id,
                        entry["model"],
                        entry["requests"],
                        entry["prompt_tokens"],
                        entry["completion_tokens"],
                        entry["cached_tokens"],
                        entry["total_tokens"],
                        entry["usage_date"],
                        f"{entry['usage_date']}T00:00:00Z",
                    ),
                )
                counts["usage_records"] += 1

            # 6. Mark idempotent migration complete
            dst.execute(
                """
                INSERT INTO schema_migrations (version, name, applied_at)
                VALUES (?, ?, ?)
                """,
                (MIGRATION_VERSION, MIGRATION_NAME, now_iso),
            )

        return {
            "ok": True,
            "skipped": False,
            "dry_run": False,
            "default_user_id": default_user_id,
            "active_persona_id": active_persona_id,
            "target_db": str(target_path),
            "counts": counts,
        }
    finally:
        for conn in (yui_conn, chat_conn, rem_conn):
            if conn is not None:
                conn.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently migrate v1 Yui-Core SQLite/JSON data into v2 yui_kernel.db"
    )
    parser.add_argument(
        "--legacy-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to legacy v1 data directory (default: data/)",
    )
    parser.add_argument(
        "--target-db",
        type=Path,
        default=PROJECT_ROOT / "data" / "yui_kernel.db",
        help="Path to target v2 SQLite database (default: data/yui_kernel.db)",
    )
    parser.add_argument("--user-id", default="owner", help="Default user_id for legacy data")
    parser.add_argument(
        "--persona-id",
        default="persona_e6ed39b6",
        help="Fallback active persona_id if missing from legacy config",
    )
    parser.add_argument(
        "--timezone",
        default="Europe/Madrid",
        help="Default timezone for migrated user_profiles",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count records without creating or modifying the target database",
    )
    args = parser.parse_args(argv)
    summary = migrate_v1_to_v2(
        args.legacy_dir,
        args.target_db,
        default_user_id=args.user_id,
        default_persona_id=args.persona_id,
        default_timezone=args.timezone,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
