"""Tests for scene classification, habitat, multi-user isolation, and proactive engine."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.llm.prompt_builder import build_static_system_prompt
from kernel.schemas import DeviceCapabilitySchema
from kernel.services.activity import (
    build_time_awareness_block,
    classify_scene,
    filter_fresh_events,
    format_activity_digest,
)
from kernel.services.bond import BondService
from kernel.services.budget import BackgroundBudgetGuard
from kernel.services.emotion import EmotionService
from kernel.services.habitat import HabitatService
from kernel.services.inner_mind import InnerMindService
from kernel.services.life import LifeService
from kernel.services.memory import MemoryService
from kernel.services.proactive import ProactiveService
from kernel.services.usage import UsageService
from kernel.storage.database import KernelDatabase
from kernel.storage.repositories import KernelRepository
from kernel.tools.registry import ToolRegistry


class _FakeProactiveLLM:
    def __init__(self, *, should_speak: bool = True, msg: str = "[动作:开心] 这轮番茄钟完成得真棒~") -> None:
        self.should_speak = should_speak
        self.msg = msg
        self.json_calls: list[dict[str, Any]] = []

    def has_api_key(self) -> bool:
        return True

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        user_id: str = "owner",
        channel: str = "bg",
        source: str = "bg",
        is_background: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.json_calls.append(
            {
                "messages": messages,
                "user_id": user_id,
                "channel": channel,
                "source": source,
                "is_background": is_background,
            }
        )
        if source.startswith("life"):
            return {
                "activity": "在安静的小桌边翻书",
                "mood": "平静愉悦",
                "thought": "今天也过得很充实",
                "diary_note": "窗边光影很好看。",
            }
        return {
            "should_speak": self.should_speak,
            "topic_tag": "专注完成",
            "message": self.msg if self.should_speak else "",
        }


class ServicesAndProactiveTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "kernel.db"
        self.config = KernelConfig(
            core_token="test-token",
            db_path=self.db_path,
            timezone="Europe/Madrid",
            bg_allowed_users=("owner",),
            bg_llm_daily_limit=10,
            llm_api_key="dummy-key",
        )
        self.db = KernelDatabase(self.db_path)
        self.db.init_schema()
        self.repo = KernelRepository(self.db)
        self.repo.ensure_ready()
        self.bus = EventBus()
        self.tools = ToolRegistry()

    async def asyncTearDown(self) -> None:
        self.bus.close_all()
        self._tmp.cleanup()

    def _build_services(self, llm: Any) -> dict[str, Any]:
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
        usage = UsageService(self.repo, self.config, budget)
        return {
            "budget": budget,
            "emotion": emotion,
            "habitat": habitat,
            "memory": memory,
            "life": life,
            "bond": bond,
            "inner_mind": inner_mind,
            "proactive": proactive,
            "usage": usage,
        }

    async def test_non_desktop_events_and_habitat_sensing(self) -> None:
        llm = _FakeProactiveLLM()
        svcs = self._build_services(llm)
        habitat: HabitatService = svcs["habitat"]

        # Scene classification without any Windows process_name / window_title
        self.assertEqual(
            classify_scene("focus_completed", payload={"task_title": "高数复习"}),
            "study_focus",
        )
        self.assertEqual(
            classify_scene("pomodoro_completed", payload={"duration_minutes": 25}),
            "study_focus",
        )
        self.assertEqual(
            classify_scene("environment", payload={"temperature_c": 23.5, "humidity": 48}),
            "environment",
        )

        # Register an online hardware/client capability on bus & test habitat sense
        self.repo.set_active("owner")
        self.bus.devices.register_capabilities(
            "conn-esp32",
            user_id="owner",
            device_id="esp32-desk",
            device_name="Desk Lamp",
            capabilities=[DeviceCapabilitySchema(name="toggle_lamp", description="Toggle desk lamp")],
        )
        snap = habitat.sense(
            "owner",
            active_scene="study_focus",
            latest_event={"event_type": "environment", "payload": {"temperature_c": 23.5, "light_lux": 320}},
            now=datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(snap["room_id"], "study_desk")
        self.assertEqual(snap["sensor_vitals"]["temperature_c"], 23.5)
        self.assertEqual(snap["sensor_vitals"]["light_lux"], 320)
        self.assertGreaterEqual(snap["online_ws_devices"], 1)

    async def test_multi_user_isolation_across_services(self) -> None:
        llm = _FakeProactiveLLM()
        svcs = self._build_services(llm)
        emotion: EmotionService = svcs["emotion"]
        memory: MemoryService = svcs["memory"]
        bond: BondService = svcs["bond"]
        usage: UsageService = svcs["usage"]

        self.repo.get_or_create_profile("owner")
        self.repo.get_or_create_profile("guest")

        # Emotion isolation
        emotion.on_user_message("owner", self.config.default_persona_id, "你真好，好喜欢你！")
        emo_owner = emotion.get_state("owner", self.config.default_persona_id)
        emo_guest = emotion.get_state("guest", self.config.default_persona_id)
        self.assertGreater(emo_owner["affection"], emo_guest["affection"])

        # Memory & Bond isolation
        memory.create_memory("owner", self.config.default_persona_id, content="主人喜欢喝美式咖啡")
        self.assertEqual(len(memory.list_memories("owner", persona_id=self.config.default_persona_id)), 1)
        self.assertEqual(len(memory.list_memories("guest", persona_id=self.config.default_persona_id)), 0)

        bond.record_chat_interaction(
            "owner",
            self.config.default_persona_id,
            "谢谢你一直陪着我~",
            user_mood={"mood": "happy"},
        )
        owner_bond = bond.get_bond_summary("owner", self.config.default_persona_id)
        guest_bond = bond.get_bond_summary("guest", self.config.default_persona_id)
        self.assertEqual(owner_bond["warm_moments_count"], 1)
        self.assertEqual(owner_bond["memory_count"], 1)
        self.assertEqual(guest_bond["warm_moments_count"], 0)
        self.assertEqual(guest_bond["memory_count"], 0)

        # Usage scope isolation ("user" vs "global")
        today = time_utils.local_date_str("Europe/Madrid")
        self.repo.record_usage(
            user_id="owner", channel="web", source="chat", model="m", is_background=False, total_tokens=100, usage_date=today
        )
        self.repo.record_usage(
            user_id="guest", channel="web", source="chat", model="m", is_background=True, total_tokens=50, usage_date=today
        )
        self.assertEqual(usage.get_stats(scope="day", user_id="owner", now_date=today)["total_tokens"], 100)
        self.assertEqual(usage.get_stats(scope="day", user_id="guest", now_date=today)["total_tokens"], 50)
        self.assertEqual(usage.get_stats(scope="day", user_id=None, now_date=today)["total_tokens"], 150)

    async def test_proactive_focus_completed_and_budget_guard(self) -> None:
        llm = _FakeProactiveLLM(should_speak=True, msg="[动作:开心] 25分钟番茄钟搞定啦，喝口水歇两分钟吧。")
        svcs = self._build_services(llm)
        proactive: ProactiveService = svcs["proactive"]

        events: list[dict[str, Any]] = []
        self.bus.subscribe("proactive_message", events.append)

        now_utc = datetime(2026, 6, 15, 13, 0, tzinfo=timezone.utc)
        now_iso = time_utils.to_iso_utc(now_utc)
        self.repo.set_active("owner", timestamp=now_iso)

        res = await proactive.on_event(
            "owner",
            "focus_completed",
            {"task_title": "微积分习题", "duration_minutes": 25},
            channel="lingyuan_study",
            now=now_utc,
        )
        self.assertTrue(res["spoke"])
        self.assertEqual(res["action"], "happy")
        self.assertNotIn("[动作:", res["reply"])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["payload"]["action"], "happy")

        # Verify static system prompt in messages[0] and is_background=True
        proactive_call = [c for c in llm.json_calls if c["source"].startswith("proactive:")][0]
        self.assertTrue(proactive_call["is_background"])
        persona = self.repo.ensure_default_persona(self.config.default_persona_id)
        self.assertEqual(proactive_call["messages"][0]["content"], build_static_system_prompt(persona))

        # Guest user blocked by allowlist BEFORE LLM call
        self.repo.set_active("guest", timestamp=now_iso)
        calls_before = len(llm.json_calls)
        res_guest = await proactive.on_event(
            "guest",
            "focus_completed",
            {"task_title": "英语背词", "duration_minutes": 25},
            channel="lingyuan_study",
            now=now_utc,
        )
        self.assertFalse(res_guest["spoke"])
        self.assertIn("user_not_allowed", res_guest["skipped"])
        self.assertEqual(len(llm.json_calls), calls_before)

    async def test_stale_desktop_events_and_short_term_memory_expire(self) -> None:
        llm = _FakeProactiveLLM()
        svcs = self._build_services(llm)
        habitat: HabitatService = svcs["habitat"]

        now_utc = datetime(2026, 6, 15, 19, 0, tzinfo=timezone.utc)
        now_local = now_utc.astimezone(time_utils.resolve_timezone("Europe/Madrid"))
        stale_desktop_iso = time_utils.to_iso_utc(now_utc - timedelta(minutes=45))
        recent_desktop_iso = time_utils.to_iso_utc(now_utc - timedelta(minutes=10))
        live_desktop_iso = time_utils.to_iso_utc(now_utc - timedelta(minutes=1))
        fresh_study_iso = time_utils.to_iso_utc(now_utc - timedelta(minutes=40))

        events = [
            {
                "event_type": "window_heartbeat",
                "process_name": "chrome.exe",
                "window_title": "Yui Core · 控制台 - Google Chrome",
                "timestamp": stale_desktop_iso,
            },
            {
                "event_type": "focus_completed",
                "payload": {"task_title": "概率论刷题", "duration_minutes": 25},
                "timestamp": fresh_study_iso,
            },
        ]

        fresh = filter_fresh_events(events, now=now_local, timezone="Europe/Madrid")
        self.assertEqual(len(fresh), 1)
        self.assertEqual(fresh[0]["event_type"], "focus_completed")

        digest = format_activity_digest(events, timezone="Europe/Madrid", now=now_local)
        self.assertNotIn("控制台", digest)
        self.assertIn("概率论刷题", digest)

        # Habitat discards stale (>30m) desktop event & resets stale scene to general
        self.repo.set_active("owner", timestamp=time_utils.to_iso_utc(now_utc))
        snap_stale = habitat.sense(
            "owner",
            active_scene="browsing",
            latest_event=events[0],
            now=now_utc,
        )
        self.assertEqual(snap_stale["active_scene"], "general")

        # 10m-old desktop event says "近期在" (not "当前正在"), 1m-old says "当前正在"
        recent_digest = format_activity_digest(
            [{"event_type": "window_heartbeat", "process_name": "code.exe", "window_title": "demo.py - VS Code", "timestamp": recent_desktop_iso}],
            timezone="Europe/Madrid",
            now=now_local,
        )
        self.assertIn("近期在", recent_digest)
        self.assertNotIn("当前正在", recent_digest)

        live_digest = format_activity_digest(
            [{"event_type": "window_heartbeat", "process_name": "code.exe", "window_title": "demo.py - VS Code", "timestamp": live_desktop_iso}],
            timezone="Europe/Madrid",
            now=now_local,
        )
        self.assertIn("当前正在", live_digest)

        # Short-term memory older than 6h is excluded from build_time_awareness_block
        stale_stm = {"content": "在看控制台", "created_at": time_utils.to_iso_utc(now_utc - timedelta(hours=8))}
        fresh_stm = {"content": "复习线性代数", "created_at": time_utils.to_iso_utc(now_utc - timedelta(hours=1))}
        block_stale = build_time_awareness_block(now_local, {"status": "AT_PC"}, None, stale_stm, timezone="Europe/Madrid")
        block_fresh = build_time_awareness_block(now_local, {"status": "AT_PC"}, None, fresh_stm, timezone="Europe/Madrid")
        self.assertNotIn("在看控制台", block_stale)
        self.assertIn("复习线性代数", block_fresh)


if __name__ == "__main__":
    unittest.main()
