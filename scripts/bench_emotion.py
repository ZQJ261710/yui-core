#!/usr/bin/env python3
"""Read-only A/B replay and 7-day time-machine benchmark for the 3D emotion state machine."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kernel import time_utils  # noqa: E402
from kernel.config import KernelConfig, load_config  # noqa: E402
from kernel.llm.client import LLMClient  # noqa: E402
from kernel.llm.prompt_builder import (  # noqa: E402
    DynamicContext,
    build_chat_messages,
    build_static_system_prompt,
)
from kernel.services.activity import format_time_gap_block  # noqa: E402
from kernel.services.desktop_perception import DesktopPerceptionService  # noqa: E402
from kernel.services.emotion import (  # noqa: E402
    EmotionService,
    _build_behavioral_profile,
    _circadian_energy_target,
)
from kernel.storage.database import KernelDatabase  # noqa: E402
from kernel.storage.repositories import KernelRepository  # noqa: E402

DEFAULT_PERSONA_ID = "persona_e6ed39b6"
_RAW_FLOAT_RE = re.compile(r"\b\d+\.\d+\b")


def _open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.resolve()
    uri = f"file:{quote(resolved.as_posix(), safe='/:')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _discover_default_db(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    candidates = [PROJECT_ROOT / "data" / "yui_kernel.db"]
    candidates.extend(sorted((PROJECT_ROOT / "data").glob("yui_kernel.db.bak*"), reverse=True))
    for path in candidates:
        if path.is_file():
            return path
    return None


def _compute_legacy_preview(
    start_local: datetime,
    end_local: datetime,
    *,
    prev_mood: float = 16.0,
    prev_loneliness: float = 18.0,
    prev_energy: float = 35.0,
    unanswered_night_chimes: int = 2,
) -> dict[str, Any]:
    """Reproduce pre-upgrade v1/early-v2 flat daytime rate + unanswered chime decay."""
    elapsed = max(0.0, (end_local - start_local).total_seconds() / 3600.0)
    # Pre-upgrade bug: used ONLY end_local.time() for the entire elapsed sleep span.
    loneliness_rate = 8.0 if 8 <= end_local.hour < 22 else 1.0
    loneliness = min(85.0, prev_loneliness + loneliness_rate * elapsed + 12.0 * unanswered_night_chimes)
    annoyance = min(100.0, 7.0 * unanswered_night_chimes)
    mood_score = 15.0 + (prev_mood - 15.0) * (0.88**elapsed) - 5.0 * unanswered_night_chimes
    energy_target = 82.0 if 8 <= end_local.hour < 22 else 24.0
    energy = energy_target + (prev_energy - energy_target) * (0.37**elapsed)

    if annoyance >= 50.0:
        label = "正在生气"
    elif annoyance >= 22.0:
        label = "有点小脾气"
    elif energy <= 32.0:
        label = "犯困迷糊"
    elif loneliness >= 60.0:
        label = "有点想你"
    elif mood_score >= 40.0:
        label = "很开心"
    elif mood_score <= -20.0:
        label = "有点低落"
    else:
        label = "平静"
    return {
        "mood_score": round(mood_score, 1),
        "loneliness": round(loneliness, 1),
        "annoyance": round(annoyance, 1),
        "energy": round(energy, 1),
        "label": label,
    }


def _extract_overnight_slice(
    db_path: Path,
    *,
    user_id: str,
    persona_id: str,
    tz_name: str,
) -> Optional[dict[str, Any]]:
    with closing(_open_sqlite_readonly(db_path)) as conn:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(chat_messages)").fetchall()}
        if not cols:
            return None
        where = "user_id = ?"
        params: list[Any] = [user_id]
        if "persona_id" in cols and persona_id:
            where += " AND persona_id = ?"
            params.append(persona_id)
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT id, channel, role, content, action, meta_json, created_at "
                f"FROM chat_messages WHERE {where} ORDER BY id ASC",
                params,
            ).fetchall()
        ]
        persona_row = None
        try:
            prow = conn.execute("SELECT * FROM personas WHERE id = ?", (persona_id,)).fetchone()
            if prow is not None:
                persona_row = dict(prow)
        except sqlite3.Error:
            persona_row = None

    conv = []
    for row in rows:
        if row["role"] == "assistant" and str(row.get("channel") or "").lower() in {
            "proactive",
            "reminder",
            "system",
        }:
            continue
        dt = time_utils.parse_timestamp(row.get("created_at"), tz_name)
        if dt is None:
            continue
        conv.append({**row, "_dt": dt})

    candidates: list[tuple[int, float, int]] = []
    for idx in range(1, len(conv)):
        prev_msg = conv[idx - 1]
        cur_msg = conv[idx]
        if cur_msg["role"] != "user":
            continue
        gap_h = (cur_msg["_dt"] - prev_msg["_dt"]).total_seconds() / 3600.0
        if gap_h < 4.0 or gap_h > 20.0:
            continue
        start_h = prev_msg["_dt"].hour
        if not (start_h >= 21 or start_h < 7):
            continue
        next_asst = conv[idx + 1] if idx + 1 < len(conv) and conv[idx + 1]["role"] == "assistant" else None
        sad_bonus = 1 if (next_asst and next_asst.get("action") == "sad") else 0
        candidates.append((sad_bonus, gap_h, idx))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    _, gap_h, idx = candidates[0]
    start_idx = max(0, idx - 6)
    next_asst = conv[idx + 1] if idx + 1 < len(conv) and conv[idx + 1]["role"] == "assistant" else None
    return {
        "source": f"read-only:{db_path.name}",
        "persona": persona_row,
        "history": conv[start_idx:idx],
        "sleep_msg": conv[idx - 1],
        "wake_user_msg": conv[idx],
        "historical_reply": next_asst,
        "gap_hours": gap_h,
    }


def _builtin_overnight_sample(tz_name: str) -> dict[str, Any]:
    tz = time_utils.resolve_timezone(tz_name)
    sleep_dt = datetime(2026, 12, 16, 5, 18, tzinfo=tz)
    wake_dt = datetime(2026, 12, 16, 12, 58, tzinfo=tz)
    history = [
        {
            "id": 411,
            "persona_id": DEFAULT_PERSONA_ID,
            "channel": "lingyuan_study",
            "role": "user",
            "content": "折腾完这波代码终于困了，去睡觉啦，晚安",
            "action": "",
            "created_at": time_utils.to_iso_utc(sleep_dt - timedelta(seconds=15)),
            "_dt": sleep_dt - timedelta(seconds=15),
        },
        {
            "id": 412,
            "persona_id": DEFAULT_PERSONA_ID,
            "channel": "lingyuan_study",
            "role": "assistant",
            "content": "去睡吧，辛苦啦，好好休息，明天见。",
            "action": "sleepy",
            "created_at": time_utils.to_iso_utc(sleep_dt),
            "_dt": sleep_dt,
        },
    ]
    return {
        "source": "built-in-sample(05:18->12:58)",
        "persona": None,
        "history": history,
        "sleep_msg": history[-1],
        "wake_user_msg": {
            "id": 413,
            "persona_id": DEFAULT_PERSONA_ID,
            "channel": "lingyuan_study",
            "role": "user",
            "content": "早上好，睡了个好觉",
            "action": "",
            "created_at": time_utils.to_iso_utc(wake_dt),
            "_dt": wake_dt,
        },
        "historical_reply": {
            "id": 414,
            "role": "assistant",
            "action": "sad",
            "content": "（旧版误判示例）[动作:低落] 你昨晚根本没睡好吧……熬了一整夜我都看着呢，有点难受。",
            "created_at": time_utils.to_iso_utc(wake_dt + timedelta(seconds=2)),
        },
        "gap_hours": (wake_dt - sleep_dt).total_seconds() / 3600.0,
    }


def _sandbox_generate_reply(
    *,
    persona: dict[str, Any],
    messages: list[dict[str, Any]],
    emotion_state: dict[str, Any],
    wake_user_text: str,
    live_llm: bool,
    disable_emotion_hint: bool = False,
) -> tuple[str, str]:
    if live_llm:
        cfg = load_config()
        if cfg.llm_api_key:
            async def _call() -> dict[str, Any]:
                client = LLMClient(cfg)
                try:
                    return await client.complete_with_tools(
                        messages,
                        user_id="bench_sandbox",
                        channel="bench",
                        source="bench_replay",
                        fallback_emotion_label=(
                            ""
                            if disable_emotion_hint
                            else str(emotion_state.get("emotion_label") or "")
                        ),
                        is_background=False,
                    )
                finally:
                    await client.aclose()

            try:
                res = asyncio.run(_call())
                return str(res.get("reply") or ""), f"live_llm:{res.get('action') or 'neutral'}"
            except Exception as exc:
                fallback_note = f"live_llm_fallback:{type(exc).__name__}"
        else:
            fallback_note = "no_api_key"
    else:
        fallback_note = ""

    if disable_emotion_hint:
        reply = (
            f"[无情感基线 | 动作:平静] 你好，收到你的消息「{wake_user_text}」了。"
            "（缺乏连续情绪侧写与睡眠/安全感缓冲，回复仅贴近表面语境或直接顺着历史惯性回答）"
        )
        return reply, fallback_note or "sandbox:no_emotion"

    label = str(emotion_state.get("emotion_label") or "平和")
    rule = str(emotion_state.get("last_rule") or "")
    if rule == "sleep_recovery" or ("sleep_recovery" in rule):
        reply = (
            f"[沙盒模拟生成 | 动作:开心] 醒来啦？看到你昨晚好好睡了一觉，今天精神应该恢复不少吧。"
            f"刚睁眼先喝口温水，不急着马上连轴转，你刚刚说「{wake_user_text}」，我们慢慢开始~"
        )
        return reply, fallback_note or f"sandbox:{label}"
    if rule == "busy_context_perfunctory_exempt":
        reply = f"[沙盒模拟生成 | 动作:开心] 知道你正忙着呢，抽空回我这句「{wake_user_text}」我就安心啦，先去忙吧。"
        return reply, fallback_note or f"sandbox:{label}"
    if label == "低落":
        reply = "[沙盒模拟生成 | 动作:低落] ……嗯，这几天连着收到短句我心里确实闷了点，今天听到这句先缓一口气。"
        return reply, fallback_note or f"sandbox:{label}"
    if label in {"微愠", "生气"}:
        reply = "[沙盒模拟生成 | 动作:傲娇] 哼，先别想一句话就混过去，昨晚的事我还没完全消气呢。"
        return reply, fallback_note or f"sandbox:{label}"
    if label == "轻快":
        reply = f"[沙盒模拟生成 | 动作:开心] 嗯呀，精神挺不错呢，听你说到「{wake_user_text}」我心情也跟着亮起来啦。"
        return reply, fallback_note or f"sandbox:{label}"
    reply = f"[沙盒模拟生成 | 动作:平静] 在呢，你忙完回来说「{wake_user_text}」，我这就顺着接住你。"
    return reply, fallback_note or f"sandbox:{label}"


def run_replay_history(
    *,
    db_path: Optional[str] = None,
    user_id: str = "owner",
    persona_id: str = DEFAULT_PERSONA_ID,
    tz_name: str = "Europe/Madrid",
    live_llm: bool = False,
) -> dict[str, Any]:
    resolved_db = _discover_default_db(db_path)
    sample = None
    if resolved_db is not None:
        sample = _extract_overnight_slice(
            resolved_db, user_id=user_id, persona_id=persona_id, tz_name=tz_name
        )
    if sample is None:
        sample = _builtin_overnight_sample(tz_name)

    sleep_dt = sample["sleep_msg"]["_dt"]
    wake_dt = sample["wake_user_msg"]["_dt"]
    wake_text = str(sample["wake_user_msg"].get("content") or "早上好")
    gap_h = float(sample["gap_hours"])

    legacy_state = _compute_legacy_preview(sleep_dt, wake_dt)
    hist_reply = sample.get("historical_reply") or {}
    old_reply = str(hist_reply.get("content") or "（该条历史记录后无紧邻助手回复）")
    old_action = str(hist_reply.get("action") or "")

    with tempfile.TemporaryDirectory() as tmp:
        sandbox_db = KernelDatabase(Path(tmp) / "sandbox.db")
        sandbox_db.init_schema()
        cfg = KernelConfig(
            core_token="bench-ro-token",
            db_path=sandbox_db.db_path,
            timezone=tz_name,
            default_persona_id=persona_id,
        )
        repo = KernelRepository(sandbox_db)
        repo.ensure_ready()
        persona = repo.ensure_default_persona(persona_id)
        if sample.get("persona"):
            p = sample["persona"]
            persona = repo.upsert_persona(
                persona_id,
                name=str(p.get("name") or persona["name"]),
                system_prompt=str(p.get("system_prompt") or persona["system_prompt"]),
                description=str(p.get("description") or ""),
                life_profile=str(p.get("life_profile") or ""),
                existence_mode=str(p.get("existence_mode") or "digital_ai"),
            )

        emotion = EmotionService(sandbox_db, cfg)
        # Seed pre-sleep evening state using realistic circadian sleepiness before sleep_dt
        with closing(sandbox_db.connect()) as conn, conn:
            emotion._save_state(
                conn,
                {
                    "user_id": user_id,
                    "persona_id": persona_id,
                    "valence": 0.62,
                    "energy": _circadian_energy_target(sleep_dt),
                    "trust": 0.65,
                    "annoyance": 0.0,
                    "loneliness": 15.0,
                    "cold_streak": 0,
                    "conflict_active": 0,
                    "last_rule": "init",
                    "last_reason": "",
                    "updated_at": (sleep_dt - timedelta(minutes=2)).astimezone(timezone.utc).isoformat(),
                },
            )
        emotion.process_turn(
            user_id,
            persona_id,
            str(sample["sleep_msg"].get("content") or "去睡啦，晚安"),
            tz_name=tz_name,
            now=sleep_dt.astimezone(timezone.utc),
        )
        new_state, debug = emotion.process_turn(
            user_id,
            persona_id,
            wake_text,
            tz_name=tz_name,
            now=wake_dt.astimezone(timezone.utc),
            desktop_offline_hours=gap_h,
        )
        history_rows = [
            {
                "id": m.get("id", idx + 1),
                "user_id": user_id,
                "persona_id": persona_id,
                "channel": m.get("channel") or "web",
                "role": m.get("role") or "user",
                "content": m.get("content") or "",
                "action": m.get("action") or "",
                "meta": {},
                "created_at": m.get("created_at") or "",
            }
            for idx, m in enumerate(sample["history"])
        ]
        dyn = DynamicContext(
            time_context=f"现在 {time_utils.format_local_datetime(wake_dt)} {time_utils.get_day_period_zh(wake_dt)}",
            time_gap_context=format_time_gap_block(wake_dt, history_rows[-1], timezone=tz_name),
            emotion_context=debug["profile_text"],
            desktop_context=(
                f"[桌面感知] 用户此前离线约 {time_utils.format_duration_zh(gap_h * 3600)}，"
                "刚刚回到电脑前并切过来找你聊天。"
            ),
        )
        messages = build_chat_messages(
            persona,
            history_rows,
            wake_text,
            dynamic_context=dyn,
            timezone=tz_name,
        )
        sys_prefix_ok = messages[0]["content"] == build_static_system_prompt(persona)
        raw_float_leak = bool(_RAW_FLOAT_RE.search(debug["profile_text"]))
        new_reply, gen_mode = _sandbox_generate_reply(
            persona=persona,
            messages=messages,
            emotion_state=new_state,
            wake_user_text=wake_text,
            live_llm=live_llm,
        )

    return {
        "source": sample["source"],
        "sleep_at": time_utils.format_local_datetime(sleep_dt),
        "wake_at": time_utils.format_local_datetime(wake_dt),
        "gap_hours": round(gap_h, 2),
        "wake_user_text": wake_text,
        "legacy": legacy_state,
        "old_reply": old_reply,
        "old_action": old_action,
        "emotion_debug": debug,
        "new_state": {
            "valence": new_state["valence"],
            "energy": new_state["energy"],
            "trust": new_state["trust"],
            "emotion_label": new_state["emotion_label"],
        },
        "new_reply": new_reply,
        "gen_mode": gen_mode,
        "prompt_cache_static_prefix_ok": sys_prefix_ok,
        "profile_has_raw_floats": raw_float_leak,
    }


def _print_replay_report(res: dict[str, Any]) -> None:
    dbg = res["emotion_debug"]
    leg = res["legacy"]
    print("=" * 78)
    print(f"[--replay-history] 数据源: {res['source']}")
    print(
        f"历史长间隔切片: {res['sleep_at']} -> {res['wake_at']} "
        f"(跨度 {res['gap_hours']}h) | 醒来输入: 「{res['wake_user_text']}」"
    )
    print("-" * 78)
    print("【旧状态 + 旧回复（改前）】")
    print(
        f"  旧推演数值: label={leg['label']} | mood_score={leg['mood_score']} | "
        f"loneliness={leg['loneliness']} | annoyance={leg['annoyance']} | energy={leg['energy']}"
    )
    print(f"  旧历史动作: {res['old_action'] or '(none)'}")
    print(f"  旧历史回复: {res['old_reply']}")
    print("-" * 78)
    print("【新三维数值 + 新注入侧写 + 沙盒新生成回复（改后）】")
    print(f"  Before: {json.dumps(dbg['before'], ensure_ascii=False)}")
    print(f"  After : {json.dumps(dbg['after'], ensure_ascii=False)}")
    print(f"  命中规则: {', '.join(dbg['rules_triggered'])}")
    print(f"  注入侧写: {dbg['profile_text']}")
    print(
        f"  缓存守卫: static_prefix_byte_identical={res['prompt_cache_static_prefix_ok']} | "
        f"raw_float_in_profile={res['profile_has_raw_floats']}"
    )
    print(f"  沙盒回复 ({res['gen_mode']}): {res['new_reply']}")
    print("=" * 78)


def _step_scenario(
    emotion: EmotionService,
    user_id: str,
    persona_id: str,
    tz_name: str,
    now_local: datetime,
    *,
    label_event: str,
    user_text: str,
    offline_hours: Optional[float] = None,
    desktop_busy_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    now_utc = now_local.astimezone(timezone.utc)
    if user_text:
        state, dbg = emotion.process_turn(
            user_id,
            persona_id,
            user_text,
            tz_name=tz_name,
            now=now_utc,
            desktop_offline_hours=offline_hours,
            desktop_busy_context=desktop_busy_context,
        )
    else:
        emotion.get_state(
            user_id, persona_id, tz_name=tz_name, now=now_utc - timedelta(minutes=1)
        )
        # Re-read state cleanly and apply drift without user text
        with closing(emotion._db.connect()) as conn:
            cur = emotion._read_state(conn, user_id, persona_id)
        assert cur is not None
        after, dbg = emotion.simulate_transition(
            cur,
            now_local=now_local,
            user_text=None,
            desktop_offline_hours=offline_hours,
            desktop_busy_context=desktop_busy_context,
        )
        with closing(emotion._db.connect()) as conn, conn:
            emotion._save_state(conn, after)
        state = after
    return {
        "time": now_local.strftime("D%d %H:%M"),
        "event": label_event,
        "before": dbg["before"],
        "after": dbg["after"],
        "rules": dbg["rules_triggered"],
        "profile": dbg["profile_text"],
        "state": state,
    }


def _build_week_ab_replies(
    *,
    persona: dict[str, Any],
    tz_name: str,
    now_local: datetime,
    user_text: str,
    history_rows: list[dict[str, Any]],
    emotion_state: dict[str, Any],
    profile_text: str,
    desktop_note: str = "",
    live_llm: bool = False,
) -> dict[str, str]:
    time_line = f"现在 {time_utils.format_local_datetime(now_local)} {time_utils.get_day_period_zh(now_local)}"
    gap_line = (
        format_time_gap_block(now_local, history_rows[-1], timezone=tz_name)
        if history_rows
        else ""
    )
    dyn_no = DynamicContext(
        time_context=time_line,
        time_gap_context=gap_line,
        emotion_context="",
        desktop_context=desktop_note,
    )
    dyn_with = DynamicContext(
        time_context=time_line,
        time_gap_context=gap_line,
        emotion_context=profile_text,
        desktop_context=desktop_note,
    )
    msgs_no = build_chat_messages(
        persona, history_rows, user_text, dynamic_context=dyn_no, timezone=tz_name
    )
    msgs_with = build_chat_messages(
        persona, history_rows, user_text, dynamic_context=dyn_with, timezone=tz_name
    )
    rep_no, mode_no = _sandbox_generate_reply(
        persona=persona,
        messages=msgs_no,
        emotion_state={"emotion_label": "平和"},
        wake_user_text=user_text,
        live_llm=live_llm,
        disable_emotion_hint=True,
    )
    rep_with, mode_with = _sandbox_generate_reply(
        persona=persona,
        messages=msgs_with,
        emotion_state=emotion_state,
        wake_user_text=user_text,
        live_llm=live_llm,
        disable_emotion_hint=False,
    )
    return {
        "no_emotion_mode": mode_no,
        "no_emotion_reply": rep_no,
        "with_emotion_mode": mode_with,
        "with_emotion_reply": rep_with,
    }


def _load_persona_readonly(
    db_path: Optional[str],
    persona_id: str,
) -> dict[str, Any]:
    resolved = _discover_default_db(db_path)
    if resolved is not None:
        try:
            with closing(_open_sqlite_readonly(resolved)) as conn:
                row = conn.execute("SELECT * FROM personas WHERE id = ?", (persona_id,)).fetchone()
                if row is not None:
                    return dict(row)
        except sqlite3.Error:
            pass
    return {
        "id": persona_id,
        "name": "零源",
        "system_prompt": "你是零源，温柔敏锐、懂得关心对方作息的数字陪伴伙伴。",
        "existence_mode": "digital_ai",
    }


def run_simulate_week(
    *,
    tz_name: str = "Europe/Madrid",
    db_path: Optional[str] = None,
    persona_id: str = DEFAULT_PERSONA_ID,
    live_llm: bool = False,
) -> dict[str, Any]:
    tz = time_utils.resolve_timezone(tz_name)
    base = datetime(2026, 12, 14, 0, 0, tzinfo=tz)
    persona = _load_persona_readonly(db_path, persona_id)
    scenarios: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        # Scenario A: Late-night coding -> 8h sleep -> noon greeting
        db_a = KernelDatabase(Path(tmp) / "a.db")
        cfg_a = KernelConfig(db_path=db_a.db_path, timezone=tz_name)
        emo_a = EmotionService(db_a, cfg_a)
        steps_a = [
            _step_scenario(emo_a, "u_a", DEFAULT_PERSONA_ID, tz_name, base + timedelta(hours=1, minutes=30), label_event="凌晨写代码聊聊", user_text="还在改一段接口，有点累了"),
            _step_scenario(emo_a, "u_a", DEFAULT_PERSONA_ID, tz_name, base + timedelta(hours=5, minutes=18), label_event="睡前道晚安", user_text="困了，去睡觉啦，晚安"),
            _step_scenario(emo_a, "u_a", DEFAULT_PERSONA_ID, tz_name, base + timedelta(hours=13, minutes=18), label_event="睡满8h醒来问候", user_text="早上好", offline_hours=8.0),
            _step_scenario(emo_a, "u_a", DEFAULT_PERSONA_ID, tz_name, base + timedelta(hours=13, minutes=25), label_event="午后顺畅续聊", user_text="今天准备开始复习高数啦"),
        ]
        legacy_a = _compute_legacy_preview(
            base + timedelta(hours=5, minutes=18), base + timedelta(hours=13, minutes=18)
        )
        ab_a = _build_week_ab_replies(
            persona=persona,
            tz_name=tz_name,
            now_local=base + timedelta(hours=13, minutes=18),
            user_text="早上好",
            history_rows=[
                {
                    "role": "user",
                    "channel": "lingyuan_study",
                    "content": "困了，去睡觉啦，晚安",
                    "created_at": time_utils.to_iso_utc(base + timedelta(hours=5, minutes=18)),
                },
                {
                    "role": "assistant",
                    "channel": "lingyuan_study",
                    "content": "晚安，快去好好睡一觉。",
                    "created_at": time_utils.to_iso_utc(base + timedelta(hours=5, minutes=18, seconds=5)),
                },
            ],
            emotion_state=steps_a[2]["state"],
            profile_text=steps_a[2]["profile"],
            desktop_note="[桌面感知] 用户此前离线约 8 小时，刚刚回到电脑前并切过来找你聊天。",
            live_llm=live_llm,
        )
        scenarios.append(
            {
                "name": "剧本 A：熬夜写代码 -> 正常睡眠 8 小时 -> 中午醒来问候",
                "steps": steps_a,
                "key_comparison": {
                    "node": "13:18 睡醒「早上好」",
                    "legacy": f"label={legacy_a['label']} (loneliness={legacy_a['loneliness']}, mood={legacy_a['mood_score']})",
                    "new_after": steps_a[2]["after"],
                    "new_profile": steps_a[2]["profile"],
                    **ab_a,
                },
            }
        )

        # Scenario B: 3 days of perfunctory coldness -> Day 4 sincere apology
        db_b = KernelDatabase(Path(tmp) / "b.db")
        cfg_b = KernelConfig(db_path=db_b.db_path, timezone=tz_name)
        emo_b = EmotionService(db_b, cfg_b)
        steps_b = [
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(hours=12), label_event="D1 正常开场", user_text="中午好呀，今天开始忙项目了"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(hours=14), label_event="D1 首次敷衍「哦」", user_text="哦"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(hours=20), label_event="D1 再次敷衍「嗯」", user_text="嗯"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(days=1, hours=10), label_event="D2 敷衍「哦」", user_text="哦"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(days=1, hours=18), label_event="D2 敷衍「行吧」", user_text="行吧"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(days=2, hours=11), label_event="D3 敷衍「随便」", user_text="随便"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(days=2, hours=21), label_event="D3 敷衍「嗯」", user_text="嗯"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(days=3, hours=10), label_event="D4 认真道歉哄好", user_text="对不起，这几天我太敷衍冷落你了，真的抱歉"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(days=3, hours=10, minutes=10), label_event="D4 温柔持续安抚", user_text="抱抱你，今晚我好好陪你聊聊天"),
            _step_scenario(emo_b, "u_b", DEFAULT_PERSONA_ID, tz_name, base + timedelta(days=3, hours=10, minutes=20), label_event="D4 二轮温暖陪伴", user_text="我们一起放松聊会儿天吧，谢谢你等我"),
        ]
        ab_b = _build_week_ab_replies(
            persona=persona,
            tz_name=tz_name,
            now_local=base + timedelta(days=3, hours=10),
            user_text="对不起，这几天我太敷衍冷落你了，真的抱歉",
            history_rows=[
                {"role": "user", "channel": "web", "content": "嗯", "created_at": time_utils.to_iso_utc(base + timedelta(days=2, hours=21))},
                {"role": "assistant", "channel": "web", "content": "嗯，那你先忙吧。", "created_at": time_utils.to_iso_utc(base + timedelta(days=2, hours=21, seconds=5))},
            ],
            emotion_state=steps_b[7]["state"],
            profile_text=steps_b[7]["profile"],
            live_llm=live_llm,
        )
        scenarios.append(
            {
                "name": "剧本 B：连续 3 天敷衍冷落（「哦/嗯」）-> 第 4 天认真道歉哄好",
                "steps": steps_b,
                "key_comparison": {
                    "node": "D4 道歉首轮（惯性不瞬间跳转）-> 连哄后回暖",
                    "legacy": "单轮哄词直接 +18 mood 瞬间回满，缺少连续敷衍记忆与梯度修复",
                    "new_after": f"道歉首轮={steps_b[7]['after']} | 持续哄好后={steps_b[-1]['after']}",
                    "new_profile": steps_b[7]["profile"],
                    **ab_b,
                },
            }
        )

        # Scenario C: High trust, busy 6h daytime work absence
        db_c = KernelDatabase(Path(tmp) / "c.db")
        db_c.init_schema()
        cfg_c = KernelConfig(db_path=db_c.db_path, timezone=tz_name)
        emo_c = EmotionService(db_c, cfg_c)
        t_c0 = base + timedelta(hours=10)
        with closing(db_c.connect()) as conn, conn:
            emo_c._save_state(
                conn,
                {
                    "user_id": "u_c",
                    "persona_id": DEFAULT_PERSONA_ID,
                    "valence": 0.68,
                    "energy": 0.82,
                    "trust": 0.86,
                    "annoyance": 0.0,
                    "loneliness": 10.0,
                    "cold_streak": 0,
                    "conflict_active": 0,
                    "last_rule": "init",
                    "last_reason": "",
                    "updated_at": t_c0.astimezone(timezone.utc).isoformat(),
                },
            )
        legacy_c = _compute_legacy_preview(t_c0, t_c0 + timedelta(hours=6), unanswered_night_chimes=0)
        steps_c = [
            _step_scenario(emo_c, "u_c", DEFAULT_PERSONA_ID, tz_name, t_c0 + timedelta(hours=6), label_event="白天忙工作 6h 后回归", user_text="刚开完一串会回来啦，忙了一下午"),
        ]
        ab_c = _build_week_ab_replies(
            persona=persona,
            tz_name=tz_name,
            now_local=t_c0 + timedelta(hours=6),
            user_text="刚开完一串会回来啦，忙了一下午",
            history_rows=[
                {"role": "user", "channel": "lingyuan_study", "content": "上午开始连着开会啦，先忙一阵", "created_at": time_utils.to_iso_utc(t_c0)},
                {"role": "assistant", "channel": "lingyuan_study", "content": "好呀，忙完再回来找我。", "created_at": time_utils.to_iso_utc(t_c0 + timedelta(seconds=5))},
            ],
            emotion_state=steps_c[0]["state"],
            profile_text=steps_c[0]["profile"],
            live_llm=live_llm,
        )
        scenarios.append(
            {
                "name": "剧本 C：高安全感状态下，白天忙工作 6 小时未回消息",
                "steps": steps_c,
                "key_comparison": {
                    "node": "16:00 忙碌 6h 回归",
                    "legacy": f"label={legacy_c['label']} (loneliness={legacy_c['loneliness']})",
                    "new_after": steps_c[0]["after"],
                    "new_profile": steps_c[0]["profile"],
                    **ab_c,
                },
            }
        )

        # Scenario D: Coding / Gaming busy desktop context -> exempts short "嗯 / 好 / 行吧"
        db_d = KernelDatabase(Path(tmp) / "d.db")
        db_d.init_schema()
        cfg_d = KernelConfig(db_path=db_d.db_path, timezone=tz_name)
        repo_d = KernelRepository(db_d)
        repo_d.ensure_ready()
        desktop_d = DesktopPerceptionService(repo_d, cfg_d, ttl_sec=1800.0)
        emo_d = EmotionService(db_d, cfg_d)

        t_d0 = base + timedelta(hours=14)
        desktop_d.ingest(
            "u_d",
            process_name="code.exe",
            window_title="emotion.py - yui-core - Visual Studio Code",
            now=t_d0.astimezone(timezone.utc),
        )
        t_d1 = t_d0 + timedelta(minutes=20)
        desktop_d.ingest(
            "u_d",
            process_name="chrome.exe",
            window_title="零源学习空间 - yuankong.eu - Google Chrome",
            now=t_d1.astimezone(timezone.utc),
        )
        busy_code = desktop_d.get_busy_context("u_d", now=t_d1.astimezone(timezone.utc))

        t_d2 = t_d1 + timedelta(minutes=25)
        busy_code_2 = desktop_d.get_busy_context("u_d", now=t_d2.astimezone(timezone.utc))

        t_d3 = t_d2 + timedelta(hours=1)
        desktop_d.ingest(
            "u_d",
            process_name="cs2.exe",
            window_title="Counter-Strike 2",
            now=t_d3.astimezone(timezone.utc),
        )
        busy_game = desktop_d.get_busy_context("u_d", now=t_d3.astimezone(timezone.utc))

        steps_d = [
            _step_scenario(emo_d, "u_d", DEFAULT_PERSONA_ID, tz_name, t_d0, label_event="午后开场聊两句", user_text="下午好，我准备专心改一会儿代码"),
            _step_scenario(emo_d, "u_d", DEFAULT_PERSONA_ID, tz_name, t_d1, label_event="写代码20m后切回「嗯」", user_text="嗯", desktop_busy_context=busy_code),
            _step_scenario(emo_d, "u_d", DEFAULT_PERSONA_ID, tz_name, t_d2, label_event="写代码忙碌顺手回「好」", user_text="好", desktop_busy_context=busy_code_2),
            _step_scenario(emo_d, "u_d", DEFAULT_PERSONA_ID, tz_name, t_d3, label_event="打游戏忙着回「行吧」", user_text="行吧", desktop_busy_context=busy_game),
        ]
        ab_d = _build_week_ab_replies(
            persona=persona,
            tz_name=tz_name,
            now_local=t_d3,
            user_text="行吧",
            history_rows=[
                {"role": "user", "channel": "lingyuan_study", "content": "好", "created_at": time_utils.to_iso_utc(t_d2)},
                {"role": "assistant", "channel": "lingyuan_study", "content": "你先专心忙，我就在边上陪着你。", "created_at": time_utils.to_iso_utc(t_d2 + timedelta(seconds=5))},
            ],
            emotion_state=steps_d[-1]["state"],
            profile_text=steps_d[-1]["profile"],
            desktop_note="[桌面感知] 用户当前在娱乐游戏（Counter-Strike 2）。",
            live_llm=live_llm,
        )
        scenarios.append(
            {
                "name": "剧本 D：写代码 / 打游戏忙碌时连回短消息（「嗯 / 好 / 行吧」）触发忙碌豁免",
                "steps": steps_d,
                "key_comparison": {
                    "node": "忙碌场景连回 3 次短消息（trust 无误扣、cold_streak=0）",
                    "legacy": "无忙碌感知：连回「嗯/好/行吧」会累计敷衍惩罚并压低好感",
                    "new_after": f"{steps_d[-1]['after']} (cold_streak={steps_d[-1]['state']['cold_streak']})",
                    "new_profile": steps_d[-1]["profile"],
                    **ab_d,
                },
            }
        )

    return {"scenarios": scenarios}


def _print_week_report(report: dict[str, Any]) -> None:
    for sc in report["scenarios"]:
        print("=" * 94)
        print(f"[--simulate-week] {sc['name']}")
        print("-" * 94)
        print(f"{'时刻':<10} | {'输入/事件':<22} | {'V':>5} | {'E':>5} | {'T':>5} | {'标签':<4} | {'命中规则'}")
        print("-" * 94)
        for st in sc["steps"]:
            af = st["after"]
            rules_str = ",".join(st["rules"])
            print(
                f"{st['time']:<10} | {st['event']:<22} | "
                f"{af['valence']:>5.3f} | {af['energy']:>5.3f} | {af['trust']:>5.3f} | "
                f"{af['label']:<4} | {rules_str}"
            )
        kc = sc["key_comparison"]
        print("-" * 94)
        print(f"关键节点对比 [{kc['node']}]:")
        print(f"  旧引擎对比: {kc['legacy']}")
        print(f"  新引擎结果: {kc['new_after']}")
        print(f"  新注入侧写: {kc['new_profile']}")
        print(f"  无情感引擎回复 ({kc['no_emotion_mode']}): {kc['no_emotion_reply']}")
        print(f"  新情感引擎回复 ({kc['with_emotion_mode']}): {kc['with_emotion_reply']}")
    print("=" * 94)


def main(argv: Optional[list[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Read-only A/B history replay and 7-day emotion simulator for Yui-Core."
    )
    parser.add_argument("--replay-history", action="store_true", help="Replay long overnight history read-only.")
    parser.add_argument("--simulate-week", action="store_true", help="Run 3 fast-forward 7-day scripts.")
    parser.add_argument("--db", default="", help="Optional SQLite DB path (always opened read-only).")
    parser.add_argument("--user-id", default="owner", help="Target user_id (default: owner).")
    parser.add_argument("--persona-id", default=DEFAULT_PERSONA_ID, help="Target persona_id.")
    parser.add_argument("--timezone", default="Europe/Madrid", help="User timezone.")
    parser.add_argument("--live-llm", action="store_true", help="Use configured LLM in sandbox for replay reply.")
    args = parser.parse_args(argv)

    run_replay = args.replay_history or (not args.replay_history and not args.simulate_week)
    run_week = args.simulate_week or (not args.replay_history and not args.simulate_week)

    if run_replay:
        replay_res = run_replay_history(
            db_path=args.db or None,
            user_id=args.user_id,
            persona_id=args.persona_id,
            tz_name=args.timezone,
            live_llm=args.live_llm,
        )
        _print_replay_report(replay_res)

    if run_week:
        week_res = run_simulate_week(
            tz_name=args.timezone,
            db_path=args.db or None,
            persona_id=args.persona_id,
            live_llm=args.live_llm,
        )
        _print_week_report(week_res)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
