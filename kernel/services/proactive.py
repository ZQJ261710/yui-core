"""Per-user proactive companionship engine driven by study, IoT, desktop, and schedule events."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.llm.client import LLMClient
from kernel.llm.output_parser import parse_structured_output
from kernel.llm.prompt_builder import (
    DynamicContext,
    build_chat_messages,
    slice_bucketed_history,
)
from kernel.llm.prompts import PROACTIVE_CHIME_TASK_INSTRUCTION
from kernel.services.activity import (
    DEFAULT_EVENT_TTL_SEC,
    DEFAULT_STM_TTL_SEC,
    build_time_awareness_block,
    classify_scene,
    clean_window_activity,
    filter_fresh_events,
    find_last_conversation_message,
    format_activity_digest,
    format_time_gap_block,
)
from kernel.services.bond import BondService
from kernel.services.budget import BackgroundBudgetGuard
from kernel.services.desktop_perception import DesktopPerceptionService
from kernel.services.emotion import EmotionService
from kernel.services.habitat import HabitatService
from kernel.services.inner_mind import InnerMindService
from kernel.services.life import LifeService
from kernel.services.locks import UserLockManager
from kernel.services.memory import MemoryService
from kernel.storage.repositories import KernelRepository

_LOGGER = logging.getLogger(__name__)
_EVENT_TRIGGER_COOLDOWN_SEC = 180.0
_DEFAULT_CHIME_INTERVAL_SEC = 1800.0
_MAX_UNANSWERED_BEFORE_BACKOFF = 2


@dataclass(slots=True)
class UserProactiveState:
    last_chime_at: Optional[datetime] = None
    unanswered_chimes: int = 0
    last_event_trigger_at: Optional[datetime] = None
    last_event_signature: str = ""
    last_topic_tag: str = ""
    last_scene: str = "general"


def _describe_trigger_event(
    event_type: str, payload: dict[str, Any], scene: str
) -> str:
    if event_type in ("focus_completed", "pomodoro_completed"):
        task_name = str(
            payload.get("task_title") or payload.get("subject") or payload.get("label") or ""
        ).strip()
        minutes = payload.get("duration_minutes") or payload.get("minutes")
        parts = ["用户刚刚完成了一轮专注学习"]
        if task_name:
            parts.append(f"主题：{task_name}")
        if minutes is not None:
            parts.append(f"时长：{minutes} 分钟")
        return "（" + "，".join(parts) + "）"
    if event_type in ("task_updated", "study_milestone"):
        title = str(payload.get("title") or payload.get("task_title") or "").strip()
        status = str(payload.get("status") or "").strip()
        bits = [b for b in (title, status) if b]
        return f"学习任务更新：{' / '.join(bits)}" if bits else "用户刚刚更新了学习进度"
    if event_type == "presence":
        status = str(payload.get("status") or ("online" if payload.get("present") else "away"))
        return f"端侧存在状态变化：{status}"
    if event_type in ("environment", "sensor_reading"):
        metrics = []
        if payload.get("temperature_c") is not None:
            metrics.append(f"温度 {payload['temperature_c']}°C")
        if payload.get("humidity") is not None:
            metrics.append(f"湿度 {payload['humidity']}%")
        if payload.get("light_lux") is not None:
            metrics.append(f"光照 {payload['light_lux']} lux")
        if metrics:
            return "硬件环境传感器上报：" + "，".join(metrics)
        return "硬件节点上报了新的环境状态"
    if event_type == "user_returned":
        away_sec = float(payload.get("away_seconds") or 0)
        if away_sec > 0:
            return f"用户离开后重新回来了（离开了 {time_utils.format_duration_zh(away_sec)}）"
        return "用户刚刚回到了当前终端"
    if event_type == "desktop_focus_ended":
        mins = payload.get("focus_minutes")
        cat = str(payload.get("focus_category") or "专注")
        dur_hint = f"约 {mins} 分钟" if mins is not None else "一段较长时间"
        return f"用户刚刚结束了一段{dur_hint}的桌面专注（{cat}）"
    if event_type == "late_night_active":
        hour = payload.get("local_hour")
        mins = payload.get("active_minutes")
        hour_hint = f"{hour} 点多" if hour is not None else "深夜"
        dur_hint = f"，已持续活跃约 {mins} 分钟" if mins is not None else ""
        return f"已经是深夜 {hour_hint}，用户还在电脑前{dur_hint}"
    if event_type == "window_heartbeat":
        proc = str(payload.get("process_name") or "")
        title = str(payload.get("window_title") or "")
        desc = clean_window_activity(proc, title)
        return f"用户当前桌面活动：{desc or scene}"
    return f"触发事件：{event_type or 'periodic'}（场景：{scene}）"


class ProactiveService:
    """User-isolated proactive interaction engine supporting desktop, web study, and IoT events."""

    def __init__(
        self,
        repo: KernelRepository,
        llm: LLMClient,
        budget: BackgroundBudgetGuard,
        bus: EventBus,
        config: KernelConfig,
        *,
        emotion: EmotionService,
        habitat: HabitatService,
        memory: MemoryService,
        life: LifeService,
        bond: BondService,
        inner_mind: InnerMindService,
        desktop: Optional[DesktopPerceptionService] = None,
        user_locks: Optional[UserLockManager] = None,
    ) -> None:
        self._repo = repo
        self._llm = llm
        self._budget = budget
        self._bus = bus
        self._config = config
        self._emotion = emotion
        self._habitat = habitat
        self._memory = memory
        self._life = life
        self._bond = bond
        self._inner_mind = inner_mind
        self._desktop = desktop
        self._states: dict[str, UserProactiveState] = {}
        self._user_locks = user_locks if user_locks is not None else UserLockManager()

    def _state_for(self, user_id: str) -> UserProactiveState:
        return self._states.setdefault(user_id, UserProactiveState())

    def _lock_for(self, user_id: str) -> asyncio.Lock:
        return self._user_locks.get(user_id)

    def reset_unanswered(self, user_id: str) -> None:
        state = self._state_for(user_id)
        state.unanswered_chimes = 0

    def get_state_snapshot(self, user_id: str) -> dict[str, Any]:
        st = self._state_for(user_id)
        return {
            "user_id": user_id,
            "last_chime_at": time_utils.to_iso_utc(st.last_chime_at) if st.last_chime_at else None,
            "unanswered_chimes": st.unanswered_chimes,
            "last_topic_tag": st.last_topic_tag,
            "last_scene": st.last_scene,
        }

    def _can_chime_now(
        self,
        user_id: str,
        *,
        now_utc: datetime,
        now_local: datetime,
        reason: str,
        force: bool,
    ) -> tuple[bool, str]:
        if force:
            return True, "forced"
        st = self._state_for(user_id)
        presence = self._repo.get_presence(user_id)
        if reason == "periodic":
            if str(presence.get("status") or "UNKNOWN") == "AWAY":
                return False, "user_away"
            if self._desktop is not None and self._desktop.is_probe_stale_offline(
                user_id, now=now_utc
            ):
                return False, "desktop_offline"
            # Sleep/quiet hours: do not fire unsolicited periodic chimes during 23:00-08:00
            if now_local.hour >= 23 or now_local.hour < 8:
                return False, "quiet_hours"

        cooldown = max(
            60.0,
            float(getattr(self._config, "proactive_interval_sec", _DEFAULT_CHIME_INTERVAL_SEC)),
        )
        if st.unanswered_chimes >= _MAX_UNANSWERED_BEFORE_BACKOFF:
            cooldown *= min(4, 1 + st.unanswered_chimes)

        if st.last_chime_at is not None:
            elapsed = (now_utc - st.last_chime_at).total_seconds()
            if reason in (
                "focus_completed",
                "pomodoro_completed",
                "user_returned",
                "desktop_focus_ended",
                "late_night_active",
            ):
                min_gap = min(cooldown, _EVENT_TRIGGER_COOLDOWN_SEC)
            else:
                min_gap = cooldown
            if elapsed < min_gap:
                return False, "cooldown"
        return True, "ok"

    async def on_event(
        self,
        user_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        channel: str = "unknown",
        device_id: str = "",
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Evaluate whether a non-desktop or desktop event merits proactive companionship."""
        proc = str(payload.get("process_name") or "")
        title = str(payload.get("window_title") or payload.get("task_title") or "")
        scene = classify_scene(event_type, proc, title, payload)
        st = self._state_for(user_id)
        st.last_scene = scene

        # Only meaningful transitions trigger immediate proactive evaluation.
        trigger_reason_map = {
            "focus_completed": "focus_completed",
            "pomodoro_completed": "focus_completed",
            "task_updated": "study_milestone",
            "study_milestone": "study_milestone",
            "user_returned": "user_returned",
            "desktop_focus_ended": "desktop_focus_ended",
            "late_night_active": "late_night_active",
            "presence": "presence" if payload.get("present") is True or payload.get("status") == "ACTIVE" else "",
            "environment": "environment" if payload.get("notable") else "",
            "sensor_reading": "environment" if payload.get("notable") else "",
        }
        reason = trigger_reason_map.get(event_type, "")
        if not reason:
            return {"spoke": False, "skipped": "non_trigger_event", "scene": scene}

        now_utc = now.astimezone(timezone.utc) if now else time_utils.now_utc()
        sig = f"{event_type}:{channel}:{device_id}:{title[:40]}"
        if (
            st.last_event_signature == sig
            and st.last_event_trigger_at is not None
            and (now_utc - st.last_event_trigger_at).total_seconds() < _EVENT_TRIGGER_COOLDOWN_SEC
        ):
            return {"spoke": False, "skipped": "dedup_event", "scene": scene}

        st.last_event_signature = sig
        st.last_event_trigger_at = now_utc
        event_record = {
            "event_type": event_type,
            "channel": channel,
            "device_id": device_id,
            "payload": payload,
        }
        return await self.tick_user(
            user_id,
            reason=reason,
            event=event_record,
            force=False,
            now=now_utc,
        )

    async def tick_user(
        self,
        user_id: str,
        *,
        reason: str = "periodic",
        event: Optional[dict[str, Any]] = None,
        force: bool = False,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Run one isolated proactive evaluation turn for a single user."""
        lock = self._lock_for(user_id)
        if lock.locked():
            return {"spoke": False, "skipped": "busy"}

        async with lock:
            now_utc = now.astimezone(timezone.utc) if now else time_utils.now_utc()
            profile = self._repo.get_or_create_profile(
                user_id,
                default_persona_id=self._config.default_persona_id,
                default_timezone=self._config.timezone,
            )
            tz_name = str(profile.get("timezone") or self._config.timezone)
            persona_id = str(profile.get("active_persona_id") or self._config.default_persona_id)
            persona = self._repo.ensure_default_persona(persona_id)
            now_local = now_utc.astimezone(time_utils.resolve_timezone(tz_name))

            allowed_timing, timing_reason = self._can_chime_now(
                user_id,
                now_utc=now_utc,
                now_local=now_local,
                reason=reason,
                force=force,
            )
            if not allowed_timing:
                return {"spoke": False, "skipped": timing_reason}

            can_bg, bg_reason = self._budget.can_run_background_llm(
                user_id,
                require_active=not force,
                now_date=now_local.date().isoformat(),
                now_utc=now_utc,
            )
            if not can_bg:
                return {"spoke": False, "skipped": f"budget:{bg_reason}"}
            if not self._llm.has_api_key():
                return {"spoke": False, "skipped": "no_api_key"}

            st = self._state_for(user_id)
            history_rows = self._repo.get_recent_messages(user_id, limit=24)
            total_history = self._repo.count_messages_after(user_id, 0)
            bucketed_history = slice_bucketed_history(
                history_rows, total_messages=total_history
            )
            presence = self._repo.get_presence(user_id)
            stm_cutoff = time_utils.to_iso_utc(now_utc - timedelta(seconds=DEFAULT_STM_TTL_SEC))
            ev_cutoff = time_utils.to_iso_utc(now_utc - timedelta(seconds=DEFAULT_EVENT_TTL_SEC))
            latest_stm = self._repo.get_latest_short_term_memory(user_id, cutoff_iso=stm_cutoff)
            recent_events = self._repo.get_recent_activity_events(
                user_id, cutoff_iso=ev_cutoff, limit=12
            )
            fresh_events = filter_fresh_events(recent_events, now=now_local, timezone=tz_name)

            payload = (
                event.get("payload")
                if isinstance(event, dict) and isinstance(event.get("payload"), dict)
                else {}
            )
            event_type = str(event.get("event_type") or "") if isinstance(event, dict) else ""
            active_scene = classify_scene(
                event_type,
                str(payload.get("process_name") or ""),
                str(payload.get("window_title") or payload.get("task_title") or ""),
                payload,
            )
            desktop_summary = (
                self._desktop.format_context_block(user_id, now=now_utc)
                if self._desktop is not None
                else ""
            )
            if active_scene == "general" and self._desktop is not None:
                desktop_scene = self._desktop.get_active_scene(user_id, now=now_utc)
                if desktop_scene:
                    active_scene = desktop_scene
            if active_scene != "general":
                st.last_scene = active_scene

            emotion_state = self._emotion.get_state(
                user_id, persona_id, tz_name=tz_name, now=now_utc
            )
            life_state, _ = await self._life.ensure_up_to_date(
                user_id,
                persona,
                recent_chat=history_rows[-6:],
                presence=presence,
                desktop_summary=desktop_summary,
                is_background=True,
                now=now_utc,
                _lock_held=(self._life._user_locks is self._user_locks),
            )
            habitat_snap = self._habitat.sense(
                user_id,
                active_scene=st.last_scene,
                latest_event=event,
                now=now_utc,
            )
            recalled_memories = self._memory.recall_memories(
                user_id,
                persona_id,
                f"{reason} {st.last_scene} {_describe_trigger_event(event_type, payload, st.last_scene)}",
                top_k=5,
                reinforce=False,
                now=now_utc,
            )
            ritual_slot = self._bond.check_daily_ritual_slot(
                user_id, persona_id, now=now_utc
            )
            care_candidate = self._bond.pick_care_followup_candidate(
                user_id, persona_id, recent_history=history_rows, now=now_utc
            )
            discoveries = self._inner_mind.list_discoveries(
                user_id, persona_id, only_unshared=True, limit=2
            )

            extra_hints: list[str] = [
                self._habitat.format_habitat_context(habitat_snap),
                self._inner_mind.format_inner_mind_context(
                    user_id,
                    persona_id,
                    active_scene=st.last_scene,
                    latest_event=event,
                    now=now_utc,
                ),
            ]
            if ritual_slot:
                extra_hints.append(f"[今日问候时机] 可自然带上 {ritual_slot} 的问候心意。")
            if care_candidate:
                extra_hints.append(
                    f"[记挂回访线索] 记忆#{care_candidate.get('id')}：{care_candidate.get('content')}"
                )
            if discoveries:
                extra_hints.append(
                    f"[赛博小发现] 刚看到有趣的事：{discoveries[0].get('summary') or discoveries[0].get('title')}"
                )

            trigger_desc = _describe_trigger_event(event_type or reason, payload, st.last_scene)
            last_chat = find_last_conversation_message(history_rows, persona_id=persona_id)
            dyn = DynamicContext(
                time_context=build_time_awareness_block(
                    now_local,
                    presence,
                    last_chat,
                    latest_stm,
                    timezone=tz_name,
                ),
                time_gap_context=format_time_gap_block(
                    now_local,
                    last_chat,
                    timezone=tz_name,
                ),
                life_context=self._life.format_life_context_block(
                    life_state,
                    now_local=now_local,
                    tz_name=tz_name,
                ),
                emotion_context=self._emotion.format_emotion_context_block(
                    emotion_state, now_local
                ),
                activity_context=format_activity_digest(
                    fresh_events, timezone=tz_name, max_items=6, now=now_local
                ),
                memory_context=self._memory.format_memory_context_block(
                    recalled_memories, tz_name=tz_name, now=now_utc
                ),
                desktop_context=desktop_summary,
                bond_context=self._bond.format_bond_context_block(
                    user_id, persona_id, now=now_utc
                ),
                cyber_context="\n\n".join(x for x in extra_hints if x),
                online_devices_context=self._bus.devices.format_online_capabilities_context(
                    user_id
                ),
                task_instruction=f"{PROACTIVE_CHIME_TASK_INSTRUCTION}\n\n[当前触发线索]\n{trigger_desc}",
            )

            messages = build_chat_messages(
                persona,
                bucketed_history,
                f"请判断是否需要基于当前状态（{reason}）主动开口，并按 JSON Schema 输出。",
                dynamic_context=dyn,
                timezone=tz_name,
            )

            data = await self._llm.complete_json(
                messages,
                user_id=user_id,
                channel="proactive",
                source=f"proactive:{reason}",
                is_background=True,
                temperature=0.75,
                max_tokens=260,
                use_aux=False,
            )
            if not isinstance(data, dict) or not data.get("should_speak"):
                return {"spoke": False, "skipped": "model_kept_silent"}

            raw_message = str(data.get("message") or "").strip()
            topic_tag = str(data.get("topic_tag") or "").strip()[:24]
            if not raw_message:
                return {"spoke": False, "skipped": "empty_message"}

            reply_text, action_enum = parse_structured_output(
                raw_message,
                fallback_emotion_label=str(emotion_state.get("emotion_label") or ""),
            )
            if not reply_text:
                return {"spoke": False, "skipped": "blank_after_strip"}

            meta = {
                "legacy_source": "proactive",
                "topic_tag": topic_tag,
                "reason": reason,
                "scene": st.last_scene,
                "window_title": str(payload.get("window_title") or payload.get("task_title") or "")[:80],
            }
            msg_row = self._repo.add_message(
                user_id=user_id,
                persona_id=persona_id,
                channel="proactive",
                role="assistant",
                content=reply_text,
                action=action_enum.value,
                meta=meta,
                created_at=time_utils.to_iso_utc(now_utc),
            )

            st.last_chime_at = now_utc
            st.unanswered_chimes += 1
            st.last_topic_tag = topic_tag
            self._emotion.on_proactive_unanswered(
                user_id, persona_id, count=st.unanswered_chimes, tz_name=tz_name, now=now_utc
            )
            if ritual_slot:
                self._bond.mark_ritual_sent(user_id, persona_id, ritual_slot, now=now_utc)
            if care_candidate and care_candidate.get("id") is not None:
                self._bond.mark_memory_followed_up(
                    user_id, persona_id, int(care_candidate["id"]), now=now_utc
                )
            if discoveries and discoveries[0].get("id") is not None:
                self._inner_mind.mark_discovery_shared(user_id, int(discoveries[0]["id"]))

            event_payload = {
                "text": reply_text,
                "reply": reply_text,
                "action": action_enum.value,
                "topic_tag": topic_tag,
                "reason": reason,
                "scene": st.last_scene,
                "message_id": msg_row.get("id"),
            }
            self._bus.publish(
                "proactive_message",
                event_payload,
                user_id=user_id,
                channel="proactive",
            )
            return {
                "spoke": True,
                "reply": reply_text,
                "action": action_enum.value,
                "topic_tag": topic_tag,
                "message_id": msg_row.get("id"),
            }
