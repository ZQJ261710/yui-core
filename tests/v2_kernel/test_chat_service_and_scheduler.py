"""Tests for ChatService latency, prompt cache isolation, SSE, events, and KernelScheduler."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import patch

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
from kernel.services.desktop_perception import DesktopPerceptionService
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
                "max_tokens": kwargs.get("max_tokens"),
                "post_tool_max_tokens": kwargs.get("post_tool_max_tokens"),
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
                "max_tokens": kwargs.get("max_tokens"),
                "post_tool_max_tokens": kwargs.get("post_tool_max_tokens"),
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

    async def test_sleep_gap_time_awareness_stale_life_and_emotion_protection(self) -> None:
        llm = _FakeChatLLM(reply="[动作:开心] 早安，昨晚睡得好吗？")
        chat, _, refs = self._build_stack(llm)
        madrid = time_utils.resolve_timezone("Europe/Madrid")
        sleep_local = datetime(2026, 12, 16, 5, 18, tzinfo=madrid)
        wake_local = datetime(2026, 12, 16, 12, 58, tzinfo=madrid)
        sleep_utc = sleep_local.astimezone(timezone.utc)
        wake_utc = wake_local.astimezone(timezone.utc)

        persona = self.repo.ensure_default_persona(self.config.default_persona_id)
        # Seed interactive exchange at 05:18, an unanswered proactive chime 1h ago, and another persona 5m ago
        self.repo.add_message(
            user_id="owner",
            persona_id=persona["id"],
            channel="lingyuan_study",
            role="user",
            content="我去睡啦，晚安",
            created_at=time_utils.to_iso_utc(sleep_utc - timedelta(seconds=10)),
        )
        self.repo.add_message(
            user_id="owner",
            persona_id=persona["id"],
            channel="lingyuan_study",
            role="assistant",
            content="晚安呀，好好睡。",
            created_at=time_utils.to_iso_utc(sleep_utc),
        )
        self.repo.add_message(
            user_id="owner",
            persona_id=persona["id"],
            channel="proactive",
            role="assistant",
            content="中午啦，醒了记得喝水。",
            meta={"legacy_source": "proactive"},
            created_at=time_utils.to_iso_utc(wake_utc - timedelta(hours=1)),
        )
        self.repo.add_message(
            user_id="owner",
            persona_id="persona_other",
            channel="web",
            role="user",
            content="其他角色的消息",
            created_at=time_utils.to_iso_utc(wake_utc - timedelta(minutes=5)),
        )

        # Seed a stale ai_life_state (>3h old at 05:03) that must NOT bleed into 12:58 chat
        chat._life._save_update(
            "owner",
            persona["id"],
            sleep_local - timedelta(minutes=15),
            {"activity": "在等消息", "mood": "困倦又惦记", "thought": "", "diary_note": ""},
            [],
            tz_name="Europe/Madrid",
        )

        # 1. Verify EmotionService overnight sleep protection (05:18 -> 12:58 stays 平和/轻快, NOT 低落)
        chat._emotion.on_user_message(
            "owner", persona["id"], "我去睡啦，晚安", tz_name="Europe/Madrid", now=sleep_utc
        )
        wake_emo = chat._emotion.get_state(
            "owner", persona["id"], tz_name="Europe/Madrid", now=wake_utc
        )
        self.assertEqual(wake_emo["emotion_label"], "平和")
        self.assertLess(wake_emo["loneliness"], 30.0)
        self.assertGreaterEqual(wake_emo["mood_score"], 15.0)

        # Verify unanswered proactive calls during night or daytime never trigger 有点低落 / 有点小脾气
        chat._emotion.on_proactive_unanswered(
            "owner",
            persona["id"],
            count=3,
            tz_name="Europe/Madrid",
            now=datetime(2026, 12, 16, 3, 0, tzinfo=madrid).astimezone(timezone.utc),
        )
        after_night = chat._emotion.get_state(
            "owner",
            persona["id"],
            tz_name="Europe/Madrid",
            now=datetime(2026, 12, 16, 3, 1, tzinfo=madrid).astimezone(timezone.utc),
        )
        self.assertEqual(after_night["annoyance"], 0.0)
        for idx in range(1, 6):
            res_day = chat._emotion.on_proactive_unanswered(
                "owner",
                persona["id"],
                count=idx,
                tz_name="Europe/Madrid",
                now=wake_utc + timedelta(minutes=idx),
            )
            self.assertGreater(res_day["mood_score"], -20.0)
            self.assertLess(res_day["annoyance"], 22.0)

        # 2. Verify ChatService injects [时间间隔] in dynamic tail, keeps static system prompt byte-identical, and excludes stale life state
        with patch("kernel.services.chat_service.time_utils.now_utc", return_value=wake_utc):
            await chat.handle_chat(
                ChatRequest(user_id="owner", channel="lingyuan_study", message="早上好")
            )
        await self.tasks.wait_all(timeout=2.0)

        msgs1 = llm.chat_calls[0]["messages"]
        self.assertEqual(msgs1[0]["content"], build_static_system_prompt(persona))
        self.assertNotIn("[时间间隔]", msgs1[0]["content"])
        tail1 = msgs1[-1]["content"]
        self.assertIn("[时间间隔] 距离上次对话已过去约 7 小时 40 分钟。", tail1)
        self.assertLess(tail1.index("[时间间隔]"), tail1.index("早上好"))
        self.assertNotIn("困倦又惦记", tail1)

        # Persisted chat_messages must never store transient [时间间隔]
        for row in self.repo.get_recent_messages("owner", limit=20):
            self.assertNotIn("[时间间隔]", row["content"])

        # Follow-up 5 minutes later should NOT inject [时间间隔], and fresh life state IS shown
        chat._life._save_update(
            "owner",
            persona["id"],
            wake_local - timedelta(minutes=2),
            {"activity": "在窗边晒太阳", "mood": "精神不错", "thought": "", "diary_note": ""},
            [],
            tz_name="Europe/Madrid",
        )
        with patch(
            "kernel.services.chat_service.time_utils.now_utc",
            return_value=wake_utc + timedelta(minutes=5),
        ):
            await chat.handle_chat(
                ChatRequest(user_id="owner", channel="lingyuan_study", message="吃早饭了吗")
            )
        await self.tasks.wait_all(timeout=2.0)
        tail2 = llm.chat_calls[1]["messages"][-1]["content"]
        self.assertNotIn("[时间间隔]", tail2)
        self.assertIn("精神不错", tail2)

        # 3. Verify ProactiveService pauses periodic chimes when desktop probe is TTL-offline or in quiet hours
        desktop = DesktopPerceptionService(self.repo, self.config, ttl_sec=300.0)
        refs["proactive"]._desktop = desktop
        desktop.ingest("owner", process_name="code.exe", window_title="app.py", now=sleep_utc)
        self.repo.set_active("owner", timestamp=time_utils.to_iso_utc(sleep_utc))
        allowed_off, reason_off = refs["proactive"]._can_chime_now(
            "owner",
            now_utc=wake_utc,
            now_local=wake_local,
            reason="periodic",
            force=False,
        )
        self.assertFalse(allowed_off)
        self.assertEqual(reason_off, "desktop_offline")

        refs["proactive"]._desktop = None
        morning_quiet = datetime(2026, 12, 16, 7, 30, tzinfo=madrid)
        allowed_q, reason_q = refs["proactive"]._can_chime_now(
            "owner",
            now_utc=morning_quiet.astimezone(timezone.utc),
            now_local=morning_quiet,
            reason="periodic",
            force=False,
        )
        self.assertFalse(allowed_q)
        self.assertEqual(reason_q, "quiet_hours")

    async def test_short_input_max_tokens_and_context_truncation(self) -> None:
        from types import SimpleNamespace
        from fastapi.testclient import TestClient
        from kernel.app import create_app
        from kernel.llm.client import LLMClient
        from kernel.schemas import ImageAttachment

        llm = _FakeChatLLM(reply="[动作:开心] 嗯。")
        chat, _, _ = self._build_stack(llm)

        # 1. Ultra-short messages cap max_tokens to 90 in both sync & stream paths
        for short_msg in ("?", "？？？", "嗯", "😊"):
            await chat.handle_chat(ChatRequest(user_id="owner", channel="lingyuan_study", message=short_msg))
            self.assertEqual(llm.chat_calls[-1]["max_tokens"], 90)
            self.assertEqual(llm.chat_calls[-1]["post_tool_max_tokens"], 2048)

            stream_events = []
            async for ev in chat.handle_chat_stream(
                ChatRequest(user_id="owner", channel="lingyuan_study", message=short_msg)
            ):
                stream_events.append(ev)
            self.assertEqual(stream_events[-1]["event"], "done")
            self.assertEqual(llm.chat_calls[-1]["max_tokens"], 90)

        # Normal message & image message keep full max_tokens=2048
        await chat.handle_chat(
            ChatRequest(user_id="owner", channel="lingyuan_study", message="帮我解释一下这个报错原因")
        )
        self.assertEqual(llm.chat_calls[-1]["max_tokens"], 2048)

        await chat.handle_chat(
            ChatRequest(
                user_id="owner",
                channel="lingyuan_study",
                message="嗯",
                images=[ImageAttachment(mime_type="image/png", data_b64="aGVsbG8=", filename="a.png")],
            )
        )
        self.assertEqual(llm.chat_calls[-1]["max_tokens"], 2048)

        # Configured limit smaller than 90 takes precedence
        tight_cfg = KernelConfig(
            core_token="tok",
            db_path=self.db_path,
            llm_api_key="dummy",
            llm_max_tokens=64,
        )
        tight_chat, _, _ = self._build_stack(llm)
        tight_chat._config = tight_cfg
        await tight_chat.handle_chat(ChatRequest(user_id="owner", message="?"))
        self.assertEqual(llm.chat_calls[-1]["max_tokens"], 64)
        await self.tasks.wait_all(timeout=2.0)

        # 2. LLMClient lifts max_tokens cap to post_tool_max_tokens once a tool executes
        recorded_max_tokens: list[int] = []

        class _FakeCompletions:
            def __init__(self) -> None:
                self._step = 0

            async def create(self, **kwargs: Any) -> Any:
                recorded_max_tokens.append(int(kwargs["max_tokens"]))
                step = self._step
                self._step += 1
                if kwargs.get("stream"):
                    async def _gen():
                        if step == 0:
                            yield SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(index=0, id="tc1", function=SimpleNamespace(name="dummy_tool", arguments="{}"))]))],
                                usage=None,
                            )
                        else:
                            yield SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content="[动作:开心] 查好啦，完整内容如下。", tool_calls=None))],
                                usage={"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                            )
                    return _gen()
                if step == 0:
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[SimpleNamespace(id="tc1", type="function", function=SimpleNamespace(name="dummy_tool", arguments="{}"))]))],
                        usage={"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                    )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="[动作:开心] 查好啦，完整内容如下。", tool_calls=None))],
                    usage={"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                )

        async def _dummy_exec(name: str, args: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True, "value": 42}

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
        real_llm = LLMClient(self.config, repo=self.repo, primary_client=fake_client)
        tool_def = [{"type": "function", "function": {"name": "dummy_tool", "parameters": {"type": "object", "properties": {}}}}]
        res_tool = await real_llm.complete_with_tools(
            [{"role": "user", "content": "?"}],
            tools=tool_def,
            tool_executor=_dummy_exec,
            max_tokens=90,
            post_tool_max_tokens=2048,
        )
        self.assertEqual(res_tool["reply"], "查好啦，完整内容如下。")
        self.assertEqual(recorded_max_tokens, [90, 2048])

        recorded_max_tokens.clear()
        fake_stream_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
        stream_llm = LLMClient(self.config, repo=self.repo, primary_client=fake_stream_client)
        async for _ in stream_llm.stream_with_tools(
            [{"role": "user", "content": "?"}],
            tools=tool_def,
            tool_executor=_dummy_exec,
            max_tokens=90,
            post_tool_max_tokens=2048,
        ):
            pass
        self.assertEqual(recorded_max_tokens, [90, 2048])

        # 3. POST /v1/history/reset truncates active LLM context while preserving DB archive & long-term memory
        e2e_cfg = KernelConfig(
            core_token="reset-token",
            db_path=Path(self._tmp.name) / "reset_e2e.db",
            llm_api_key="dummy-key",
            scheduler_enabled=False,
            enabled_plugins=(),
        )
        e2e_llm = _FakeChatLLM(reply="[动作:开心] 明白。")
        app = create_app(e2e_cfg, llm_client=e2e_llm, start_scheduler=False)
        headers = {"Authorization": "Bearer reset-token"}
        with TestClient(app) as client:
            rt = app.state.runtime
            rt.repo.create_memory("owner", persona_id=e2e_cfg.default_persona_id, category="fact", content="主人喜欢喝乌龙茶")
            rt.repo.add_message(user_id="alice", persona_id=e2e_cfg.default_persona_id, channel="web", role="user", content="ALICE_ONLY_OLD_TURN")

            r1 = client.post("/v1/chat", headers=headers, json={"user_id": "owner", "channel": "lingyuan_study", "message": "PRE_RESET_SECRET_TURN"})
            self.assertEqual(r1.status_code, 200)
            sys_prefix_before = e2e_llm.chat_calls[-1]["messages"][0]["content"]
            archive_before = len(rt.repo.get_recent_messages("owner", limit=50))
            self.assertGreaterEqual(archive_before, 2)

            reset_resp = client.post("/v1/history/reset", headers=headers, json={"user_id": "owner"})
            self.assertEqual(reset_resp.status_code, 200)
            self.assertTrue(reset_resp.json()["truncated"])
            self.assertGreater(reset_resp.json()["context_cutoff_id"], 0)

            r2 = client.post("/v1/chat", headers=headers, json={"user_id": "owner", "channel": "lingyuan_study", "message": "新的一轮开始"})
            self.assertEqual(r2.status_code, 200)
            msgs_after = e2e_llm.chat_calls[-1]["messages"]
            self.assertEqual(msgs_after[0]["content"], sys_prefix_before)
            self.assertEqual(len(msgs_after), 2)
            self.assertNotIn("PRE_RESET_SECRET_TURN", str(msgs_after))

            # Archive, long-term memory, and other users remain intact
            self.assertGreaterEqual(len(rt.repo.get_recent_messages("owner", limit=50)), archive_before + 2)
            self.assertTrue(any("乌龙茶" in m["content"] for m in rt.repo.list_memories("owner")))
            alice_msgs = rt.repo.get_recent_messages(
                "alice",
                limit=20,
                after_id=int((rt.repo.get_or_create_profile("alice").get("settings") or {}).get("context_cutoff_id") or 0),
            )
            self.assertTrue(any(m["content"] == "ALICE_ONLY_OLD_TURN" for m in alice_msgs))


if __name__ == "__main__":
    unittest.main()
