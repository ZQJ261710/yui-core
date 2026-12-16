"""Per-user background companion life-state evolution service."""

from __future__ import annotations

import asyncio
import logging
from contextlib import closing
from datetime import datetime, timedelta
from typing import Any, Optional

from kernel import time_utils
from kernel.config import KernelConfig
from kernel.llm.client import LLMClient
from kernel.llm.prompts import DIGITAL_LIFE_UPDATE_SYSTEM_PROMPT, LIFE_UPDATE_SYSTEM_PROMPT
from kernel.services.budget import BackgroundBudgetGuard
from kernel.services.locks import UserLockManager
from kernel.services.memory import MemoryService
from kernel.storage.database import KernelDatabase
from kernel.storage.repositories import KernelRepository

_LOGGER = logging.getLogger(__name__)
_TS_FMT = "%Y-%m-%d %H:%M:%S"


class LifeService:
    """Evolve and persist companion daily life state per (user_id, persona_id)."""

    def __init__(
        self,
        db: KernelDatabase,
        repo: KernelRepository,
        memory: MemoryService,
        llm: LLMClient,
        budget: BackgroundBudgetGuard,
        config: KernelConfig,
        *,
        user_locks: Optional[UserLockManager] = None,
    ) -> None:
        self._db = db
        self._repo = repo
        self._memory = memory
        self._llm = llm
        self._budget = budget
        self._config = config
        self._user_locks = user_locks if user_locks is not None else UserLockManager()

    def get_user_lock(self, user_id: str) -> asyncio.Lock:
        return self._user_locks.get(user_id)

    def _user_tz(self, user_id: str) -> str:
        profile = self._repo.get_or_create_profile(
            user_id,
            default_persona_id=self._config.default_persona_id,
            default_timezone=self._config.timezone,
        )
        return str(profile.get("timezone") or self._config.timezone)

    def get_state(self, user_id: str, persona_id: str) -> Optional[dict[str, Any]]:
        self._db.init_schema(user_id=user_id)
        with closing(self._db.connect(user_id)) as conn:
            row = conn.execute(
                """
                SELECT user_id, persona_id, activity, mood, thought, day_period, updated_at
                FROM ai_life_state
                WHERE user_id = ? AND persona_id = ?
                """,
                (user_id, persona_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_recent_events(
        self,
        user_id: str,
        persona_id: str,
        *,
        limit: int = 5,
        hours: int = 24,
        now: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        self._db.init_schema(user_id=user_id)
        tz_name = self._user_tz(user_id)
        now_loc = now or time_utils.now_in_tz(tz_name)
        cutoff = (now_loc - timedelta(hours=hours)).strftime(_TS_FMT)
        with closing(self._db.connect(user_id)) as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, persona_id, created_at, day_period, activity, mood, diary_note
                FROM ai_life_events
                WHERE user_id = ? AND persona_id = ? AND created_at >= ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, persona_id, cutoff, max(1, int(limit))),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def clear_state(self, user_id: str, persona_id: Optional[str] = None) -> None:
        self._db.init_schema(user_id=user_id)
        with closing(self._db.connect(user_id)) as conn, conn:
            if persona_id:
                conn.execute(
                    "DELETE FROM ai_life_state WHERE user_id = ? AND persona_id = ?",
                    (user_id, persona_id),
                )
                conn.execute(
                    "DELETE FROM ai_life_events WHERE user_id = ? AND persona_id = ?",
                    (user_id, persona_id),
                )
            else:
                conn.execute("DELETE FROM ai_life_state WHERE user_id = ?", (user_id,))
                conn.execute("DELETE FROM ai_life_events WHERE user_id = ?", (user_id,))

    @staticmethod
    def should_evolve(
        state: Optional[dict[str, Any]],
        now_local: datetime,
        interval_minutes: int = 60,
        *,
        tz_name: str = time_utils.DEFAULT_TIMEZONE,
    ) -> bool:
        if state is None:
            return True
        updated_dt = time_utils.parse_timestamp(state.get("updated_at"), tz_name)
        if updated_dt is None:
            return True
        elapsed_min = max(0.0, (now_local - updated_dt).total_seconds() / 60.0)
        if elapsed_min >= interval_minutes:
            return True
        current_period = time_utils.get_day_period_zh(now_local)
        min_period_gap = min(20, max(5, interval_minutes // 3))
        if state.get("day_period") != current_period and elapsed_min >= min_period_gap:
            return True
        return False

    def _save_update(
        self,
        user_id: str,
        persona_id: str,
        now_local: datetime,
        update: dict[str, str],
        recent_events: list[dict[str, Any]],
        *,
        tz_name: str,
    ) -> None:
        now_str = now_local.strftime(_TS_FMT)
        day_period = time_utils.get_day_period_zh(now_local)
        activity = update["activity"]
        mood = update["mood"]
        thought = update.get("thought", "")
        diary_note = update.get("diary_note", "") or activity

        skip_event = False
        if recent_events:
            latest = recent_events[-1]
            latest_dt = time_utils.parse_timestamp(latest.get("created_at"), tz_name)
            if (
                latest.get("diary_note") == diary_note
                and latest_dt is not None
                and (now_local - latest_dt).total_seconds() < 300
            ):
                skip_event = True

        with closing(self._db.connect(user_id)) as conn, conn:
            conn.execute(
                """
                INSERT INTO ai_life_state (
                    user_id, persona_id, activity, mood, thought, day_period, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, persona_id) DO UPDATE SET
                    activity = excluded.activity,
                    mood = excluded.mood,
                    thought = excluded.thought,
                    day_period = excluded.day_period,
                    updated_at = excluded.updated_at
                """,
                (user_id, persona_id, activity, mood, thought, day_period, now_str),
            )
            if not skip_event:
                conn.execute(
                    """
                    INSERT INTO ai_life_events (
                        user_id, persona_id, created_at, day_period, activity, mood, diary_note
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, persona_id, now_str, day_period, activity, mood, diary_note),
                )

    async def ensure_up_to_date(
        self,
        user_id: str,
        persona: dict[str, Any],
        *,
        force: bool = False,
        recent_chat: Optional[list[dict[str, Any]]] = None,
        presence: Optional[dict[str, Any]] = None,
        desktop_summary: str = "",
        interval_minutes: int = 60,
        is_background: bool = True,
        now: Optional[datetime] = None,
        _lock_held: bool = False,
    ) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
        kwargs = {
            "force": force,
            "recent_chat": recent_chat,
            "presence": presence,
            "desktop_summary": desktop_summary,
            "interval_minutes": interval_minutes,
            "is_background": is_background,
            "now": now,
        }
        if _lock_held:
            return await self._ensure_up_to_date_locked(user_id, persona, **kwargs)
        async with self.get_user_lock(user_id):
            return await self._ensure_up_to_date_locked(user_id, persona, **kwargs)

    async def _ensure_up_to_date_locked(
        self,
        user_id: str,
        persona: dict[str, Any],
        *,
        force: bool = False,
        recent_chat: Optional[list[dict[str, Any]]] = None,
        presence: Optional[dict[str, Any]] = None,
        desktop_summary: str = "",
        interval_minutes: int = 60,
        is_background: bool = True,
        now: Optional[datetime] = None,
    ) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
        persona_id = persona["id"]
        tz_name = self._user_tz(user_id)
        zone = time_utils.resolve_timezone(tz_name)
        now_loc = (
            time_utils.now_in_tz(tz_name)
            if now is None
            else (now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone))
        )

        state = self.get_state(user_id, persona_id)
        events = self.get_recent_events(user_id, persona_id, limit=5, hours=24, now=now_loc)
        if not force and not self.should_evolve(
            state, now_loc, interval_minutes, tz_name=tz_name
        ):
            return state, events
        if not self._llm.has_api_key():
            return state, events
        if is_background:
            allowed, _ = self._budget.can_run_background_llm(user_id)
            if not allowed:
                return state, events

        is_digital = persona.get("existence_mode", "digital_ai") == "digital_ai"
        mem_stats = self._memory.get_stats(user_id, persona_id)
        weekday = time_utils.get_weekday_zh(now_loc)
        day_period = time_utils.get_day_period_zh(now_loc)
        parts = [
            f"角色名称：{persona.get('name', 'Yui')}",
            f"角色人设：\n{str(persona.get('system_prompt') or '').strip()}",
        ]
        life_profile = str(persona.get("life_profile") or "").strip()
        if life_profile:
            parts.append(f"个人习惯与数字生活偏好：\n{life_profile}")
        parts.append(
            f"当前真实时间：{time_utils.format_local_datetime(now_loc)}（{weekday} · {day_period}）"
        )
        if is_digital:
            parts.append(
                f"数字空间现状：当前记忆库里共有 {mem_stats['total']} 条长期记忆"
                f"（其中核心置顶 {mem_stats['pinned']} 条）。"
            )
        if state:
            parts.append(
                f"上一刻的状态：{state.get('activity', '')}｜心情：{state.get('mood', '')}"
            )
        if events:
            ev_lines = [f"- [{ev.get('day_period', '')}] {ev.get('diary_note', '')}" for ev in events[-5:]]
            parts.append("最近 24 小时的轨迹：\n" + "\n".join(ev_lines))
        if recent_chat:
            chat_lines = []
            for m in recent_chat[-4:]:
                who = "用户" if m.get("role") == "user" else "你"
                snippet = (m.get("content") or "").replace("\n", " ")[:60]
                if snippet:
                    chat_lines.append(f"- {who}: {snippet}")
            if chat_lines:
                parts.append("最近互动印象：\n" + "\n".join(chat_lines))
        if presence and presence.get("status") == "AT_PC":
            parts.append("补充感知：对方此刻大概率在设备前。")
        elif presence and presence.get("status") == "AWAY":
            parts.append("补充感知：对方此刻离开了设备。")
        if desktop_summary:
            parts.append(f"桌面状态参考：{desktop_summary}")
        parts.append("请输出此刻新的 JSON 状态：")

        sys_prompt = (
            DIGITAL_LIFE_UPDATE_SYSTEM_PROMPT if is_digital else LIFE_UPDATE_SYSTEM_PROMPT
        )
        try:
            parsed = await self._llm.complete_json(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "\n\n".join(parts)},
                ],
                user_id=user_id,
                channel="system",
                source="life_update",
                is_background=is_background,
                temperature=0.85,
                max_tokens=1024,
                use_aux=True,
            )
            default_act = (
                "安安静静待在赛博空间里，听着时间一点点流过"
                if is_digital
                else "安静待在屋里发了会儿呆"
            )
            update = {
                "activity": str(parsed.get("activity") or "").strip() or default_act,
                "mood": str(parsed.get("mood") or "").strip() or "平静",
                "thought": str(parsed.get("thought") or "").strip(),
                "diary_note": str(parsed.get("diary_note") or "").strip(),
            }
            self._save_update(user_id, persona_id, now_loc, update, events, tz_name=tz_name)
            state = self.get_state(user_id, persona_id)
            events = self.get_recent_events(user_id, persona_id, limit=5, hours=24, now=now_loc)
        except Exception as exc:
            _LOGGER.warning("Life update failed for %s: %s", user_id, exc)
        return state, events

    @staticmethod
    def format_life_context_block(
        state: Optional[dict[str, Any]],
        *,
        now_local: Optional[datetime] = None,
        tz_name: str = time_utils.DEFAULT_TIMEZONE,
        max_age_sec: float = 10800.0,
    ) -> str:
        if not state:
            return ""
        if now_local is not None and state.get("updated_at"):
            updated_dt = time_utils.parse_timestamp(state.get("updated_at"), tz_name)
            if updated_dt is not None:
                zone = time_utils.resolve_timezone(tz_name)
                ref_now = (
                    now_local.replace(tzinfo=zone)
                    if now_local.tzinfo is None
                    else now_local.astimezone(zone)
                )
                if (ref_now - updated_dt).total_seconds() > max(0.0, float(max_age_sec)):
                    return ""
        line = f"你刚才：{state['activity']}（{state['mood']}）"
        if state.get("thought"):
            line += f"，心里在想「{state['thought']}」"
        return line
