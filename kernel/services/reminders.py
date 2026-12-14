"""Per-user reminder firing with guaranteed template fallback when budget/LLM is unavailable."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.llm.client import LLMClient
from kernel.llm.output_parser import parse_structured_output
from kernel.llm.prompt_builder import build_history_messages, build_static_system_prompt
from kernel.schemas import ActionEnum
from kernel.services.budget import BackgroundBudgetGuard
from kernel.storage.repositories import KernelRepository

_LOGGER = logging.getLogger(__name__)


def _template_reminder_text(row: dict[str, Any]) -> str:
    title = str(row.get("title") or "").strip() or "你设置的事项"
    note = str(row.get("note") or "").strip()
    if note:
        return f"时间到啦，记得「{title}」哦～（{note}）"
    return f"时间到啦，记得「{title}」哦～"


class ReminderService:
    """Manage user reminders and guarantee timely firing with zero-LLM fallback."""

    def __init__(
        self,
        repo: KernelRepository,
        llm: LLMClient,
        budget: BackgroundBudgetGuard,
        bus: EventBus,
        config: KernelConfig,
    ) -> None:
        self._repo = repo
        self._llm = llm
        self._budget = budget
        self._bus = bus
        self._config = config

    def list_reminders(
        self, user_id: str, *, status: str = "pending", limit: int = 50
    ) -> list[dict[str, Any]]:
        return self._repo.list_reminders(user_id, status=status, limit=limit)

    def create_reminder(
        self,
        user_id: str,
        *,
        title: str,
        due_at: str,
        repeat_rule: str = "none",
        note: str = "",
        channel: str = "all",
    ) -> dict[str, Any]:
        return self._repo.create_reminder(
            user_id,
            title=title,
            due_at=due_at,
            repeat_rule=repeat_rule,
            note=note,
            channel=channel,
            source="api",
        )

    def cancel_reminder(self, user_id: str, reminder_id: int) -> Optional[dict[str, Any]]:
        return self._repo.cancel_reminder(user_id, reminder_id)

    def delete_reminder(self, user_id: str, reminder_id: int) -> bool:
        return self._repo.delete_reminder(user_id, reminder_id)

    async def fire_due_reminders_for_user(
        self, user_id: str, *, now_local: Optional[datetime] = None
    ) -> list[dict[str, Any]]:
        profile = self._repo.get_or_create_profile(
            user_id,
            default_persona_id=self._config.default_persona_id,
            default_timezone=self._config.timezone,
        )
        tz_name = str(profile.get("timezone") or self._config.timezone)
        persona_id = str(profile.get("active_persona_id") or self._config.default_persona_id)
        persona = self._repo.ensure_default_persona(persona_id)

        cur_local = now_local or time_utils.now_in_tz(tz_name)
        claimed = self._repo.claim_due_reminders(user_id, cur_local)
        if not claimed:
            return []

        results: list[dict[str, Any]] = []
        history = self._repo.get_recent_messages(user_id, limit=8)

        for row in claimed:
            reply_text = ""
            action = ActionEnum.HAPPY.value
            used_fallback = True

            can_llm, _ = self._budget.can_run_background_llm(
                user_id, now_date=cur_local.date().isoformat()
            )
            if self._llm.has_api_key() and can_llm:
                try:
                    details = [f"提醒事项：{row['title']}"]
                    if row.get("note"):
                        details.append(f"备注：{row['note']}")
                    if row.get("repeat_rule") not in (None, "", "none"):
                        details.append(f"重复规则：{row['repeat_rule']}")
                    details.append("请用你的口吻现在就自然地提醒用户，说一两句轻松的口语，不要括号动作描写。")
                    msgs = [
                        {"role": "system", "content": build_static_system_prompt(persona)},
                        *build_history_messages(history, timezone=tz_name),
                        {"role": "user", "content": "\n".join(details)},
                    ]
                    gen = await self._llm.complete_with_tools(
                        msgs,
                        tools=None,
                        user_id=user_id,
                        channel=row.get("channel") or "all",
                        source="reminder",
                        fallback_emotion_label="很开心",
                        is_background=True,
                        temperature=0.8,
                        max_tokens=256,
                    )
                    candidate = (gen.get("reply") or "").strip()
                    if candidate:
                        clean, parsed_act = parse_structured_output(
                            candidate, fallback_emotion_label="很开心"
                        )
                        if clean:
                            reply_text = clean
                            action = parsed_act.value
                            used_fallback = False
                except Exception as exc:
                    _LOGGER.warning(
                        "Reminder #%s LLM polish failed for %s (using template fallback): %s",
                        row["id"],
                        user_id,
                        exc,
                    )

            if not reply_text:
                reply_text = _template_reminder_text(row)
                action = ActionEnum.HAPPY.value
                used_fallback = True

            target_channel = str(row.get("channel") or "all")
            saved_msg = self._repo.add_message(
                user_id=user_id,
                persona_id=persona_id,
                channel=target_channel,
                role="assistant",
                content=reply_text,
                action=action,
                meta={
                    "legacy_source": "reminder",
                    "reminder_id": row["id"],
                    "title": row["title"],
                    "due_at": row["due_at"],
                    "repeat_rule": row["repeat_rule"],
                    "used_fallback": used_fallback,
                },
            )
            payload = {
                "reminder": row,
                "reply": reply_text,
                "action": action,
                "message_id": saved_msg["id"],
                "used_fallback": used_fallback,
            }
            self._bus.publish(
                "reminder_fired",
                payload,
                user_id=user_id,
                channel=target_channel,
            )
            results.append(payload)

        return results
