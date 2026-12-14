"""Tests for ChatService latency, prompt cache isolation, SSE, events, and KernelScheduler."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.llm.output_parser import parse_structured_output
from kernel.llm.prompt_builder import build_static_system_prompt
from kernel.scheduler import KernelScheduler
from kernel.schemas import ChatRequest, DeviceCapabilitySchema, EventRequest
from kernel.services.bond import BondService
from kernel.services.budget import BackgroundBudgetGuard
from kernel.services.chat_service import ChatService
from kernel.services.emotion import EmotionService
from kernel.services.habitat import HabitatService
from kernel.services.inner_mind import InnerMindService
from kernel.services.life import LifeService
from kernel.services.memory import MemoryService
from kernel.services.mutter import MutterAndVoiceService
from kernel.services.proactive import ProactiveService
from kernel.services.reminders import ReminderService
from kernel.services.tasks import BackgroundTaskManager
from kernel.storage.database import KernelDatabase
from kernel.storage.repositories import KernelRepository
from kernel.tools.registry import ToolRegistry


class _FakeChatLLM:
    def __init__(self, *, reply: str = "[动作:害羞] 收到啦，我们一起开始吧~") -> None:
        self.reply = reply
        self.chat_calls: list[dict[str, Any]] = []

    def has_api_key(self) -> bool:
        return True

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        tool_executor: Any = None,
        user_id: str = "owner",
        channel: str = "web",
        source: str = "chat",
        fallback_emotion_label: str = "",
        is_background: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.chat_calls.append(
            {
                "messages": messages,
                "tools": tools,
                "user_id": user_id,
                "channel": channel,
                "source": source,
                "is_background": is_background,
            }
        )
        clean, action = parse_structured_output(self.reply)
        return {
            "reply": clean,
            "action": action.value,
            "tool_trace": [],
            "pending_approvals": [],
            "attachments": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
            "model": "fake-chat",
        }

    async def stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        tool_executor: Any = None,
        user_id: str = "owner",
        channel: str = "web",
        source: str = "chat",
        fallback_emotion_label: str = "",
        is_background: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        self.chat_calls.append(
            {
                "messages": messages,
                "tools": tools,
                "user_id": user_id,
                "channel": channel,
                "source": source,
                "is_background": is_background,
            }
        )
        clean, action = parse_structured_output(self.reply)
        yield {"event": "action", "data": {"action": action.value}}
        for ch in clean:
            yield {"event": "delta", "data": {"text": ch}}
        yield {
            "event": "done",
            "data": {
                "reply": clean,
                "action": action.value,
                "tool_trace": [],
                "pending_approvals": [],
                "attachments": [],
                "usage": {"total_tokens": 15},
            },
        }

    async def complete_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"should_speak": False}


class ChatServiceAndSchedulerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "kernel.db"
        self.config = KernelConfig(
            core_token="test-token",
            db_path=self.db_path,
            timezone="Europe/Madrid",
            bg_allowed_users=("owner",),
            bg_llm_daily_limit=1,
            llm_api_key="dummy-key",
        )
        self.db = KernelDatabase(self.db_path)
        self.db.init_schema()
        self.repo = KernelRepository(self.db)
        self.repo.ensure_ready()
        self.bus = EventBus()
        self.tools = ToolRegistry()
        self.tasks = BackgroundTaskManager()

    async def asyncTearDown(self) -> None:
        await self.tasks.shutdown(timeout=2.0)
        self.bus.close_all()
        self._tmp.cleanup()

    def _build_stack(self, llm: Any) -> tuple[ChatService, KernelScheduler, dict[str, Any]]:
        budget = BackgroundBudgetGuard(self.config, self.repo, self.bus)
        emotion = EmotionService(self.db, self.config)
        habitat = HabitatService(self.repo, self.bus, self.config)
        memory = MemoryService(self.repo, llm, budget, self.config)
        life = LifeService(self.db, self.repo, memory, llm, budget, self.config)
        bond = BondService(self.db, self.repo, emotion, memory, llm, budget, self.bus, self.config)
        inner_mind = InnerMindService(
            self.db, self.repo, habitat, memory, llm, self.tools, budget, self.bus, self.config
        )
        proactive = ProactiveService(
            self.repo,
            llm,
            budget,
            self.bus,
            self.config,
            emotion=emotion,
            habitat=habitat,
            memory=memory,
            life=life,
            bond=bond,
            inner_mind=inner_mind,
        )
        reminders = ReminderService(self.repo, llm, budget, self.bus, self.config)
        mutter = MutterAndVoiceService(self.bus)
        chat = ChatService(
            self.repo,
            llm,
            self.tools,
            self.bus,
            self.config,
            self.tasks,
            emotion=emotion,
            habitat=habitat,
            memory=memory,
            life=life,
            bond=bond,
            inner_mind=inner_mind,
            proactive=proactive,
            mutter=mutter,
        )
        sched = KernelScheduler(
            self.repo,
            self.config,
            self.bus,
            budget,
            self.tasks,
            reminders=reminders,
            proactive=proactive,
            life=life,
            inner_mind=inner_mind,
            memory=memory,
            emotion=emotion,
            mutter=mutter,
        )
        return chat, sched, {"inner_mind": inner_mind, "reminders": reminders, "proactive": proactive}

    async def test_chat_low_latency_post_hooks_and_transient_context_isolation(self) -> None:
        llm = _FakeChatLLM()
        chat, _, refs = self._build_stack(llm)

        # Gate post-chat appraisal behind an event; handle_chat MUST return before it finishes.
        post_started = asyncio.Event()
        post_release = asyncio.Event()
        post_finished = asyncio.Event()

        async def _slow_appraise(*args: Any, **kwargs: Any) -> dict[str, Any]:
            post_started.set()
            await post_release.wait()
            post_finished.set()
            return {}

        refs["inner_mind"].appraise_chat_exchange = _slow_appraise

        # Exhaust background daily limit first -> interactive chat MUST still work!
        today = time_utils.local_date_str("Europe/Madrid")
        self.repo.record_usage(
            user_id="owner",
            channel="proactive",
            source="proactive",
            model="m",
            is_background=True,
            usage_date=today,
        )

        # Register online WS capability -> appears in DynamicContext tail, NEVER in static prompt or DB
        self.bus.devices.register_capabilities(
            "conn-study",
            user_id="owner",
            device_id="lingyuan-web",
            device_name="Study Timer",
            capabilities=[DeviceCapabilitySchema(name="start_pomodoro", description="Start 25m focus")],
        )

        req = ChatRequest(
            user_id="owner",
            channel="lingyuan_study",
            message="今天来复习高数",
            context={"nickname": "零源", "todo_count": 3, "secret_ephemeral_tag": "TRANSIENT_CTX_XYZ"},
        )
        resp = await asyncio.wait_for(chat.handle_chat(req), timeout=1.0)
        self.assertTrue(resp.ok)
        self.assertEqual(resp.action.value, "shy")
        self.assertFalse(post_finished.is_set())  # Did NOT block handle_chat return!

        # Verify static system prompt + transient DynamicContext injection
        sent_messages = llm.chat_calls[0]["messages"]
        persona = self.repo.ensure_default_persona(self.config.default_persona_id)
        self.assertEqual(sent_messages[0]["content"], build_static_system_prompt(persona))
        self.assertIn("TRANSIENT_CTX_XYZ", sent_messages[-1]["content"])
        self.assertIn("start_pomodoro", sent_messages[-1]["content"])
        self.assertFalse(llm.chat_calls[0]["is_background"])

        # Verify persisted chat_messages NEVER contain DynamicContext or client context
        persisted = self.repo.get_recent_messages("owner", limit=10)
        self.assertEqual(len(persisted), 2)
        for row in persisted:
            self.assertNotIn("TRANSIENT_CTX_XYZ", row["content"])
            self.assertNotIn("start_pomodoro", row["content"])
            self.assertNotIn("参考背景", row["content"])

        # Release background task and confirm clean completion
        await asyncio.wait_for(post_started.wait(), timeout=1.0)
        post_release.set()
        await asyncio.wait_for(self.tasks.wait_all(timeout=2.0), timeout=2.0)
        self.assertTrue(post_finished.is_set())

    async def test_chat_stream_and_non_desktop_event_ingestion(self) -> None:
        llm = _FakeChatLLM(reply="[动作:开心] 好呀，一起打卡吧")
        chat, _, _ = self._build_stack(llm)

        chunks = [
            item
            async for item in chat.handle_chat_stream(
                ChatRequest(user_id="owner", channel="web", message="打卡")
            )
        ]
        events = [c["event"] for c in chunks]
        self.assertEqual(events[0], "action")
        self.assertEqual(events[-1], "done")
        self.assertIn("delta", events)
        self.assertEqual(chunks[-1]["data"]["action"], "happy")
        self.assertEqual(chunks[-1]["data"]["reply"], "好呀，一起打卡吧")
        await self.tasks.wait_all(timeout=2.0)

        ev_res = await chat.handle_event(
            EventRequest(
                user_id="owner",
                channel="esp32",
                device_id="desk-sensor-1",
                event_type="environment",
                payload={"temperature_c": 24.1, "light_lux": 200},
            ),
            trigger_proactive_inline=True,
        )
        self.assertTrue(ev_res["ok"])
        self.assertEqual(ev_res["scene"], "environment")
        devices = self.repo.list_devices("owner")
        self.assertEqual(devices[0]["device_id"], "desk-sensor-1")

    async def test_scheduler_reentrancy_and_per_user_fault_isolation(self) -> None:
        llm = _FakeChatLLM()
        chat, sched, refs = self._build_stack(llm)

        now_utc = datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc)
        now_local = now_utc.astimezone(time_utils.resolve_timezone("Europe/Madrid"))
        due_str = (now_local - timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M")

        self.repo.create_reminder("user_a", title="Bad User Task", due_at=due_str)
        self.repo.create_reminder("user_b", title="Good User Task", due_at=due_str)

        orig_fire = refs["reminders"].fire_due_reminders_for_user

        async def _faulty_user_a(uid: str, *, now_local: Any = None) -> list[dict[str, Any]]:
            if uid == "user_a":
                raise RuntimeError("boom on user_a")
            return await orig_fire(uid, now_local=now_local)

        refs["reminders"].fire_due_reminders_for_user = _faulty_user_a
        summary = await sched.tick_reminders(
            now_local_by_user={"user_a": now_local, "user_b": now_local}
        )
        self.assertIn("user_a", summary["errors"])
        self.assertEqual(len(summary["fired"]["user_b"]), 1)
        self.assertEqual(summary["fired"]["user_b"][0]["reminder"]["title"], "Good User Task")

        # Reentrancy test on tick_proactive: concurrent call for busy user skips cleanly
        self.repo.set_active("owner", timestamp=time_utils.to_iso_utc(time_utils.now_utc()))
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _slow_proactive(uid: str, **kwargs: Any) -> dict[str, Any]:
            entered.set()
            await release.wait()
            return {"spoke": False, "skipped": "done"}

        refs["proactive"].tick_user = _slow_proactive
        first_task = asyncio.create_task(sched.tick_proactive(force=True))
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        second_res = await sched.tick_proactive(force=True)
        self.assertIn("owner", second_res["skipped"])
        release.set()
        await first_task
        await sched.stop(timeout=2.0)

    async def test_scheduler_tick_autonomy_runs_full_pipeline_and_lifecycle_maintenance(self) -> None:
        llm = _FakeChatLLM()
        _, sched, _ = self._build_stack(llm)

        # Seed a stale, low-importance memory from 60 days ago so lifecycle maintenance archives it
        stale_iso = time_utils.to_iso_utc(time_utils.now_utc() - timedelta(days=60))
        self.repo.get_or_create_profile(
            "owner",
            default_persona_id=self.config.default_persona_id,
            default_timezone=self.config.timezone,
        )
        self.repo.create_memory(
            "owner",
            self.config.default_persona_id,
            content="很久以前的一次临时测试偏好",
            importance=0.1,
            strength=0.5,
            status="active",
            timestamp=stale_iso,
        )

        # Ensure wildcard '*' in bg_allowed_users does not synthesize a literal '*' candidate
        wildcard_cfg = KernelConfig(
            core_token="test-token",
            db_path=self.db_path,
            timezone="Europe/Madrid",
            bg_allowed_users=("*",),
            bg_llm_daily_limit=1,
            llm_api_key="dummy-key",
        )
        sched._config = wildcard_cfg
        self.assertNotIn("*", sched._candidate_bg_users())
        self.assertIn("owner", sched._candidate_bg_users())

        sched._config = self.config
        summary = await sched.tick_autonomy(force=False)
        self.assertEqual(summary["errors"], {})
        self.assertIn("owner", summary["results"])
        res_owner = summary["results"]["owner"]
        self.assertEqual(res_owner["archived_memories"], 1)
        self.assertIs(res_owner["explored"], False)
        self.assertIs(res_owner["reflected"], False)
        self.assertIs(res_owner["mutter"], False)

        archived = self.repo.list_memories("owner", persona_id=self.config.default_persona_id, status="archived")
        self.assertEqual(len(archived), 1)
        await sched.stop(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
