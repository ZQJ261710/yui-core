"""Tests for background LLM budget circuit breaker and reminder template fallback."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.services.budget import BackgroundBudgetGuard
from kernel.services.reminders import ReminderService
from kernel.storage.database import KernelDatabase
from kernel.storage.repositories import KernelRepository


class _FakeLLM:
    def __init__(self, *, reply: str = "[动作:开心] 时间到啦，快去休息一下吧~", fail: bool = False) -> None:
        self.reply = reply
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def has_api_key(self) -> bool:
        return True

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        user_id: str = "owner",
        channel: str = "web",
        source: str = "chat",
        fallback_emotion_label: str = "",
        is_background: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "messages": messages,
                "user_id": user_id,
                "channel": channel,
                "source": source,
                "is_background": is_background,
            }
        )
        if self.fail:
            raise RuntimeError("simulated upstream timeout")
        from kernel.llm.output_parser import parse_structured_output

        clean, action = parse_structured_output(self.reply)
        return {"reply": clean, "action": action.value}


class BackgroundBudgetAndRemindersTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "kernel.db"
        self.config = KernelConfig(
            core_token="test-token",
            db_path=self.db_path,
            timezone="Europe/Madrid",
            bg_allowed_users=("owner",),
            bg_llm_daily_limit=2,
            bg_active_window_hours=3.0,
            llm_api_key="dummy-key",
        )
        self.db = KernelDatabase(self.db_path)
        self.db.init_schema()
        self.repo = KernelRepository(self.db)
        self.repo.ensure_ready()
        self.bus = EventBus()

    async def asyncTearDown(self) -> None:
        self.bus.close_all()
        self._tmp.cleanup()

    async def test_budget_guard_allowlist_recency_and_daily_limit(self) -> None:
        guard = BackgroundBudgetGuard(self.config, self.repo, self.bus)

        # Non-allowed user is rejected immediately
        ok, reason = guard.can_run_background_llm("guest", require_active=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "user_not_allowed")

        # Allowed user with no WS and no activity fails require_active=True
        ok, reason = guard.can_run_background_llm("owner", require_active=True)
        self.assertFalse(ok)
        self.assertEqual(reason, "user_inactive")

        # Once active or WS connected, passes
        now = time_utils.now_utc()
        self.repo.set_active("owner", timestamp=time_utils.to_iso_utc(now))
        ok, reason = guard.can_run_background_llm("owner", require_active=True, now_utc=now)
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

        # Exhaust daily limit (bg_llm_daily_limit = 2)
        today_local = time_utils.local_date_str("Europe/Madrid", now=now)
        self.repo.record_usage(
            user_id="owner",
            channel="proactive",
            source="proactive:periodic",
            model="deepseek-chat",
            is_background=True,
            usage_date=today_local,
        )
        self.repo.record_usage(
            user_id="owner",
            channel="memory",
            source="memory_extract",
            model="deepseek-chat",
            is_background=True,
            usage_date=today_local,
        )
        # Interactive usage must NOT count toward background limit
        ok_after, reason_after = guard.can_run_background_llm(
            "owner", require_active=False, now_date=today_local, now_utc=now
        )
        self.assertFalse(ok_after)
        self.assertEqual(reason_after, "daily_bg_limit_reached")

    async def test_reminder_fires_polished_and_falls_back_when_budget_exhausted_or_failed(self) -> None:
        now_utc = datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc)
        now_local = now_utc.astimezone(time_utils.resolve_timezone("Europe/Madrid"))
        due_str = (now_local - timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M")

        events: list[dict[str, Any]] = []
        self.bus.subscribe("reminder_fired", events.append)

        # Case 1: Budget available -> LLM polishes reminder & strips [动作:...]
        llm = _FakeLLM(reply="[动作:开心] 记得喝口温水歇一歇呀~")
        guard = BackgroundBudgetGuard(self.config, self.repo, self.bus)
        svc = ReminderService(self.repo, llm, guard, self.bus, self.config)  # type: ignore[arg-type]

        self.repo.create_reminder("owner", title="喝水休息", due_at=due_str, note="保护嗓子")
        fired = await svc.fire_due_reminders_for_user("owner", now_local=now_local)
        self.assertEqual(len(fired), 1)
        self.assertFalse(fired[0]["used_fallback"])
        self.assertEqual(fired[0]["action"], "happy")
        self.assertNotIn("[动作:", fired[0]["reply"])
        self.assertEqual(len(llm.calls), 1)
        self.assertTrue(llm.calls[0]["is_background"])

        # Case 2: Exhaust daily budget -> Reminder MUST still fire via template fallback
        today_local = now_local.date()
        self.repo.record_usage(
            user_id="owner",
            channel="bg",
            source="proactive",
            model="m",
            is_background=True,
            usage_date=today_local.isoformat(),
        )
        self.repo.record_usage(
            user_id="owner",
            channel="bg",
            source="life",
            model="m",
            is_background=True,
            usage_date=today_local.isoformat(),
        )
        self.repo.create_reminder("owner", title="吃午饭", due_at=due_str)
        fired2 = await svc.fire_due_reminders_for_user("owner", now_local=now_local)
        self.assertEqual(len(fired2), 1)
        self.assertTrue(fired2[0]["used_fallback"])
        self.assertIn("吃午饭", fired2[0]["reply"])
        self.assertEqual(len(llm.calls), 1)  # LLM was NOT called again

        # Case 3: User NOT in allowlist -> Still fires template reminder on time
        self.repo.create_reminder("guest_user", title="背单词", due_at=due_str)
        fired3 = await svc.fire_due_reminders_for_user("guest_user", now_local=now_local)
        self.assertEqual(len(fired3), 1)
        self.assertTrue(fired3[0]["used_fallback"])
        self.assertIn("背单词", fired3[0]["reply"])

        # Case 4: LLM throws -> Still degrades cleanly to template
        failing_llm = _FakeLLM(fail=True)
        cfg_unlimited = KernelConfig(
            core_token="test-token",
            db_path=self.db_path,
            timezone="Europe/Madrid",
            bg_allowed_users=("owner",),
            bg_llm_daily_limit=99,
            llm_api_key="dummy-key",
        )
        svc_fail = ReminderService(
            self.repo,
            failing_llm,  # type: ignore[arg-type]
            BackgroundBudgetGuard(cfg_unlimited, self.repo, self.bus),
            self.bus,
            cfg_unlimited,
        )
        self.repo.create_reminder("owner", title="提交周报", due_at=due_str)
        fired4 = await svc_fail.fire_due_reminders_for_user("owner", now_local=now_local)
        self.assertEqual(len(fired4), 1)
        self.assertTrue(fired4[0]["used_fallback"])
        self.assertIn("提交周报", fired4[0]["reply"])

        # All 4 reminder_fired events delivered through EventBus
        self.assertEqual(len(events), 4)
        self.assertEqual(events[2]["user_id"], "guest_user")


if __name__ == "__main__":
    unittest.main()
