"""Unit tests for the continuous 3D emotion state machine, Schema v4 migration, and A/B bench."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi.testclient import TestClient

from kernel import time_utils
from kernel.app import create_app
from kernel.config import KernelConfig
from kernel.llm.output_parser import parse_structured_output
from kernel.llm.prompt_builder import build_static_system_prompt
from kernel.services.desktop_perception import DesktopPerceptionService
from kernel.services.emotion import EmotionService
from kernel.storage.database import SCHEMA_VERSION, KernelDatabase
from kernel.storage.repositories import KernelRepository
from scripts import bench_emotion

_DIGIT_RE = re.compile(r"\d")


class _FakeEmotionChatLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.json_sources: list[str] = []

    def has_api_key(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        fallback_emotion_label: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append({"messages": messages, "fallback": fallback_emotion_label})
        clean, action = parse_structured_output("[动作:开心] 醒来精神不错吧~")
        return {
            "reply": clean,
            "action": action.value,
            "tool_trace": [],
            "pending_approvals": [],
            "attachments": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            "model": "fake-emotion-llm",
        }

    async def stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        fallback_emotion_label: str = "",
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        self.calls.append({"messages": messages, "fallback": fallback_emotion_label})
        clean, action = parse_structured_output("[动作:开心] 我们慢慢来~")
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
                "usage": {"total_tokens": 18},
            },
        }

    async def complete_json(self, *args: Any, source: str = "bg", **kwargs: Any) -> dict[str, Any]:
        self.json_sources.append(str(source))
        return {"should_speak": False}


class EmotionEngineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "emotion.db"
        self.cfg = KernelConfig(
            core_token="emo-test-token",
            db_path=self.db_path,
            timezone="Europe/Madrid",
            enabled_plugins=(),
            scheduler_enabled=False,
            llm_api_key="dummy-key",
        )
        self.db = KernelDatabase(self.db_path)
        self.db.init_schema()
        self.repo = KernelRepository(self.db)
        self.repo.ensure_ready()
        self.emotion = EmotionService(self.db, self.cfg)
        self.madrid = time_utils.resolve_timezone("Europe/Madrid")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_schema_v4_idempotent_migration_from_v3_emotion_table(self) -> None:
        legacy_path = Path(self._tmp.name) / "legacy_v3.db"
        with closing(sqlite3.connect(legacy_path)) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    applied_at TEXT NOT NULL
                );
                INSERT INTO schema_migrations VALUES (3, 'v2_memory_persona_isolation', '2026-12-10T00:00:00Z');
                CREATE TABLE ai_emotion_state (
                    user_id TEXT NOT NULL DEFAULT 'owner',
                    persona_id TEXT NOT NULL,
                    energy REAL NOT NULL,
                    mood_score REAL NOT NULL,
                    annoyance REAL NOT NULL,
                    loneliness REAL NOT NULL,
                    affection REAL NOT NULL,
                    last_reason TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, persona_id)
                );
                INSERT INTO ai_emotion_state VALUES (
                    'owner', 'persona_e6ed39b6', 64.0, 20.0, 0.0, 12.0, 72.0,
                    'legacy note', '2026-12-15T23:00:00+00:00'
                );
                """
            )

        migrated_db = KernelDatabase(legacy_path)
        migrated_db.init_schema()
        migrated_db.init_schema(force=True)  # Idempotent re-run must not clobber

        with closing(sqlite3.connect(legacy_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = dict(
                conn.execute(
                    "SELECT * FROM ai_emotion_state WHERE user_id = 'owner'"
                ).fetchone()
            )
            versions = [
                r[0]
                for r in conn.execute(
                    "SELECT version FROM schema_migrations ORDER BY version"
                ).fetchall()
            ]
        self.assertIn(SCHEMA_VERSION, versions)
        self.assertAlmostEqual(row["valence"], 0.60, places=3)
        self.assertAlmostEqual(row["energy_norm"], 0.64, places=3)
        self.assertAlmostEqual(row["trust"], 0.72, places=3)
        self.assertEqual(row["cold_streak"], 0)
        self.assertEqual(row["conflict_active"], 0)
        self.assertEqual(row["friction_started_at"], "")
        self.assertEqual(row["last_rule"], "migrated_v3")

    def test_sleep_recovery_vs_unresolved_conflict_sleep_inertia(self) -> None:
        t_sleep = datetime(2026, 12, 16, 5, 18, tzinfo=self.madrid)
        t_wake = datetime(2026, 12, 16, 13, 18, tzinfo=self.madrid)

        # Normal overnight sleep (05:18 -> 13:18) heals energy & stays warm/calm
        self.emotion.process_turn(
            "owner",
            "persona_e6ed39b6",
            "忙完了去睡觉啦，晚安",
            tz_name="Europe/Madrid",
            now=t_sleep.astimezone(timezone.utc),
        )
        wake_state, wake_dbg = self.emotion.process_turn(
            "owner",
            "persona_e6ed39b6",
            "早上好",
            tz_name="Europe/Madrid",
            now=t_wake.astimezone(timezone.utc),
            desktop_offline_hours=8.0,
        )
        self.assertIn("sleep_recovery", wake_dbg["rules_triggered"])
        self.assertGreaterEqual(wake_state["energy"], 0.78)
        self.assertGreaterEqual(wake_state["valence"], 0.60)
        self.assertIn(wake_state["emotion_label"], {"平和", "轻快"})
        self.assertNotIn("低落", wake_state["emotion_label"])

        # Unresolved conflict before sleep preserves emotional guard after waking
        self.emotion.process_turn(
            "conflict_user",
            "persona_e6ed39b6",
            "烦死了，不想理你",
            tz_name="Europe/Madrid",
            now=t_sleep.astimezone(timezone.utc),
        )
        hurt_after_sleep, hurt_dbg = self.emotion.process_turn(
            "conflict_user",
            "persona_e6ed39b6",
            "早",
            tz_name="Europe/Madrid",
            now=t_wake.astimezone(timezone.utc),
            desktop_offline_hours=8.0,
        )
        self.assertIn("sleep_with_unresolved_conflict", hurt_dbg["rules_triggered"])
        self.assertGreaterEqual(hurt_after_sleep["energy"], 0.70)
        self.assertIn(hurt_after_sleep["emotion_label"], {"微愠", "生气", "低落"})

    def test_high_trust_emotional_damping_and_cold_streak_apology_curve(self) -> None:
        base = datetime(2026, 12, 14, 10, 0, tzinfo=self.madrid)

        # High trust buffers a 6h busy daytime absence and a first short reply
        with closing(self.db.connect()) as conn, conn:
            self.emotion._save_state(
                conn,
                {
                    "user_id": "high_t",
                    "persona_id": "p1",
                    "valence": 0.68,
                    "energy": 0.82,
                    "trust": 0.88,
                    "annoyance": 0.0,
                    "loneliness": 10.0,
                    "cold_streak": 0,
                    "conflict_active": 0,
                    "last_rule": "init",
                    "last_reason": "",
                    "updated_at": base.astimezone(timezone.utc).isoformat(),
                },
            )
            self.emotion._save_state(
                conn,
                {
                    "user_id": "low_t",
                    "persona_id": "p1",
                    "valence": 0.68,
                    "energy": 0.82,
                    "trust": 0.35,
                    "annoyance": 0.0,
                    "loneliness": 10.0,
                    "cold_streak": 0,
                    "conflict_active": 0,
                    "last_rule": "init",
                    "last_reason": "",
                    "updated_at": base.astimezone(timezone.utc).isoformat(),
                },
            )

        high_6h, high_dbg = self.emotion.process_turn(
            "high_t",
            "p1",
            "刚开完会，忙到现在才看手机",
            tz_name="Europe/Madrid",
            now=(base + timedelta(hours=6)).astimezone(timezone.utc),
        )
        self.assertIn("high_trust_absence_buffer", high_dbg["rules_triggered"])
        self.assertEqual(high_6h["emotion_label"], "平和")

        high_oh, oh_dbg = self.emotion.process_turn(
            "high_t",
            "p1",
            "哦",
            tz_name="Europe/Madrid",
            now=(base + timedelta(hours=6, minutes=10)).astimezone(timezone.utc),
        )
        self.assertIn("perfunctory_buffered_by_trust", oh_dbg["rules_triggered"])
        self.assertEqual(high_oh["emotion_label"], "平和")

        # High trust vs low trust offense drop comparison
        low_off, _ = self.emotion.process_turn(
            "low_t",
            "p1",
            "你真无聊，滚",
            tz_name="Europe/Madrid",
            now=(base + timedelta(minutes=5)).astimezone(timezone.utc),
        )
        high_off, _ = self.emotion.process_turn(
            "high_t",
            "p1",
            "你真无聊，滚",
            tz_name="Europe/Madrid",
            now=(base + timedelta(hours=6, minutes=15)).astimezone(timezone.utc),
        )
        self.assertGreater(high_off["valence"], low_off["valence"])

        # Multi-day perfunctory streak erodes to 低落, preserves trust inertia & real span, and fluctuates energy
        self.emotion.process_turn(
            "streak_u", "p1", "今天继续努力吧", tz_name="Europe/Madrid", now=base.astimezone(timezone.utc)
        )
        perfunctory_schedule = [
            (timedelta(hours=4), "哦"),    # D14 14:00 (starts friction_started_at)
            (timedelta(hours=10), "嗯"),   # D14 20:00
            (timedelta(days=1, hours=0), "哦"),    # D15 10:00 (morning high energy)
            (timedelta(days=1, hours=8), "行吧"),  # D15 18:00
            (timedelta(days=2, hours=1), "随便"),  # D16 11:00
            (timedelta(days=2, hours=11), "嗯"),   # D16 21:00 (night lower energy)
        ]
        last_st: dict[str, Any] = {}
        daytime_morning_e = 0.0
        evening_night_e = 0.0
        for delta, msg in perfunctory_schedule:
            cur_local = base + delta
            last_st, _ = self.emotion.process_turn(
                "streak_u",
                "p1",
                msg,
                tz_name="Europe/Madrid",
                now=cur_local.astimezone(timezone.utc),
            )
            if cur_local.hour == 10:
                daytime_morning_e = last_st["energy"]
            elif cur_local.hour == 21:
                evening_night_e = last_st["energy"]

        self.assertEqual(last_st["emotion_label"], "低落")
        self.assertLessEqual(last_st["valence"], 0.36)
        self.assertGreaterEqual(last_st["trust"], 0.55)  # Trust inertia prevents halving
        self.assertGreater(daytime_morning_e - evening_night_e, 0.12)  # Circadian fluctuation works

        apology_st, apology_dbg = self.emotion.process_turn(
            "streak_u",
            "p1",
            "对不起，这几天太敷衍冷落你了，真的抱歉",
            tz_name="Europe/Madrid",
            now=(base + timedelta(days=3, hours=0)).astimezone(timezone.utc),
        )
        self.assertIn("apology_gradual_repair", apology_dbg["rules_triggered"])
        self.assertGreater(apology_st["valence"], last_st["valence"])
        self.assertEqual(apology_st["emotion_label"], "低落")  # Inertial step, not instant "轻快"!
        self.assertIn("三天", apology_dbg["profile_text"])
        self.assertIsNone(_DIGIT_RE.search(apology_dbg["profile_text"]))

        warm1, _ = self.emotion.process_turn(
            "streak_u",
            "p1",
            "抱抱你，今晚我好好陪你聊聊天",
            tz_name="Europe/Madrid",
            now=(base + timedelta(days=3, hours=0, minutes=10)).astimezone(timezone.utc),
        )
        warm2, _ = self.emotion.process_turn(
            "streak_u",
            "p1",
            "谢谢你一直等我，我们一起放松聊会儿吧",
            tz_name="Europe/Madrid",
            now=(base + timedelta(days=3, hours=0, minutes=20)).astimezone(timezone.utc),
        )
        self.assertGreater(warm1["valence"], apology_st["valence"])
        self.assertEqual(warm2["emotion_label"], "平和")

    def test_desktop_busy_context_exempts_short_replies_and_e2e_preserves_cache(self) -> None:
        desktop = DesktopPerceptionService(self.repo, self.cfg, ttl_sec=1800.0)
        t0 = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)

        # User focuses on coding for 20m, switches to self-chat, and sends short "嗯" / "好"
        desktop.ingest(
            "busy_u",
            process_name="code.exe",
            window_title="emotion.py - yui-core - Visual Studio Code",
            now=t0,
        )
        desktop.ingest(
            "busy_u",
            process_name="chrome.exe",
            window_title="零源学习空间 - yuankong.eu - Google Chrome",
            now=t0 + timedelta(minutes=20),
        )
        busy_ctx = desktop.get_busy_context("busy_u", now=t0 + timedelta(minutes=20))
        self.assertIsNotNone(busy_ctx)
        self.assertEqual(busy_ctx["category"], "coding")

        st0 = self.emotion.get_state("busy_u", "p1", tz_name="Europe/Madrid", now=t0)
        st1, dbg1 = self.emotion.process_turn(
            "busy_u",
            "p1",
            "嗯",
            tz_name="Europe/Madrid",
            now=t0 + timedelta(minutes=20),
            desktop_busy_context=busy_ctx,
        )
        self.assertIn("busy_context_perfunctory_exempt", dbg1["rules_triggered"])
        self.assertEqual(st1["trust"], st0["trust"])
        self.assertEqual(st1["cold_streak"], 0)
        self.assertEqual(st1["emotion_label"], "平和")

        # Gaming context exempts "行吧"
        desktop.ingest(
            "busy_u",
            process_name="cs2.exe",
            window_title="Counter-Strike 2",
            now=t0 + timedelta(minutes=45),
        )
        game_ctx = desktop.get_busy_context("busy_u", now=t0 + timedelta(minutes=45))
        self.assertIsNotNone(game_ctx)
        self.assertEqual(game_ctx["category"], "game")
        st2, dbg2 = self.emotion.process_turn(
            "busy_u",
            "p1",
            "行吧",
            tz_name="Europe/Madrid",
            now=t0 + timedelta(minutes=45),
            desktop_busy_context=game_ctx,
        )
        self.assertIn("busy_context_perfunctory_exempt", dbg2["rules_triggered"])
        self.assertEqual(st2["trust"], st1["trust"])
        self.assertEqual(st2["cold_streak"], 0)

        # End-to-end HTTP route wires DesktopPerceptionService.get_busy_context -> ChatResponse.emotion_debug
        llm = _FakeEmotionChatLLM()
        app = create_app(self.cfg, llm_client=llm, start_scheduler=False)
        headers = {"Authorization": f"Bearer {self.cfg.core_token}"}
        with TestClient(app) as client:
            persona = app.state.runtime.repo.ensure_default_persona(self.cfg.default_persona_id)
            expected_sys = build_static_system_prompt(persona)
            now_iso = time_utils.to_iso_utc(time_utils.now_utc())
            rep = client.post(
                "/v1/perception/desktop",
                headers=headers,
                json={
                    "user_id": "owner",
                    "process_name": "code.exe",
                    "window_title": "main.py - Visual Studio Code",
                    "idle_seconds": 1.0,
                    "timestamp": now_iso,
                },
            )
            self.assertEqual(rep.status_code, 200)
            chat_res = client.post(
                "/v1/chat",
                headers=headers,
                json={"user_id": "owner", "channel": "lingyuan_study", "message": "好"},
            )
            self.assertEqual(chat_res.status_code, 200)
            dbg_http = chat_res.json()["emotion_debug"]
            self.assertIn("busy_context_perfunctory_exempt", dbg_http["rules_triggered"])
            self.assertEqual(dbg_http["after"]["trust"], dbg_http["before"]["trust"])
            self.assertEqual(llm.calls[-1]["messages"][0]["content"], expected_sys)
            self.assertIsNone(_DIGIT_RE.search(dbg_http["profile_text"]))

    def test_behavioral_profile_prompt_cache_and_chat_emotion_debug(self) -> None:
        llm = _FakeEmotionChatLLM()
        app = create_app(self.cfg, llm_client=llm, start_scheduler=False)
        headers = {"Authorization": f"Bearer {self.cfg.core_token}"}

        with TestClient(app) as client:
            persona = app.state.runtime.repo.ensure_default_persona(self.cfg.default_persona_id)
            expected_sys = build_static_system_prompt(persona)

            r1 = client.post(
                "/v1/chat",
                headers=headers,
                json={"user_id": "owner", "channel": "lingyuan_study", "message": "早上好"},
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            dbg1 = d1["emotion_debug"]
            self.assertEqual(set(dbg1.keys()), {"before", "after", "rules_triggered", "profile_text"})
            self.assertEqual(set(dbg1["after"].keys()), {"valence", "energy", "trust", "label"})
            self.assertTrue(dbg1["profile_text"].startswith("【情绪与状态侧写】"))
            # Behavioral profile must contain zero raw floats/digits or internal dimension names
            self.assertIsNone(_DIGIT_RE.search(dbg1["profile_text"]), dbg1["profile_text"])
            for forbidden in ("valence", "trust", "energy"):
                self.assertNotIn(forbidden, dbg1["profile_text"].lower())

            # Prompt Caching guard: static system prompt byte-identical, profile strictly in tail user turn
            msgs1 = llm.calls[0]["messages"]
            self.assertEqual(msgs1[0]["content"], expected_sys)
            self.assertNotIn("【情绪与状态侧写】", msgs1[0]["content"])
            self.assertIn(dbg1["profile_text"], msgs1[-1]["content"])

            # SSE streaming path also emits emotion_debug in done event & keeps zero extra LLM calls
            r_sse = client.post(
                "/v1/chat",
                headers=headers,
                json={"user_id": "owner", "channel": "web", "message": "继续聊聊", "stream": True},
            )
            self.assertEqual(r_sse.status_code, 200)
            done_data = None
            for block in r_sse.text.strip().split("\n\n"):
                lines = block.splitlines()
                if any(line.startswith("event: done") for line in lines):
                    for line in lines:
                        if line.startswith("data:"):
                            done_data = json.loads(line[len("data:") :].strip())
            self.assertIsNotNone(done_data)
            self.assertIn("emotion_debug", done_data)
            self.assertEqual(llm.calls[1]["messages"][0]["content"], expected_sys)
            # Zero emotion LLM calls (only optional inner_mind post-chat appraisal if budget allows)
            self.assertFalse(any("emotion" in src.lower() for src in llm.json_sources))

            # Persisted chat history must NEVER include transient emotion profile
            persisted = client.get("/v1/history?user_id=owner", headers=headers).json()["messages"]
            for row in persisted:
                self.assertNotIn("【情绪与状态侧写】", row["content"])

    def test_bench_emotion_readonly_replay_and_week_simulation(self) -> None:
        ro_db = Path(self._tmp.name) / "prod_snapshot.db"
        ro_helper = KernelDatabase(ro_db)
        ro_helper.init_schema()
        ro_repo = KernelRepository(ro_helper)
        ro_repo.ensure_default_persona("persona_e6ed39b6")
        t_sleep = datetime(2026, 12, 16, 4, 18, tzinfo=timezone.utc)
        t_wake = datetime(2026, 12, 16, 11, 58, tzinfo=timezone.utc)
        ro_repo.add_message(
            user_id="owner",
            persona_id="persona_e6ed39b6",
            channel="lingyuan_study",
            role="assistant",
            content="去睡吧，晚安。",
            action="sleepy",
            created_at=time_utils.to_iso_utc(t_sleep),
        )
        ro_repo.add_message(
            user_id="owner",
            persona_id="persona_e6ed39b6",
            channel="lingyuan_study",
            role="user",
            content="早上好，刚醒",
            created_at=time_utils.to_iso_utc(t_wake),
        )
        ro_repo.add_message(
            user_id="owner",
            persona_id="persona_e6ed39b6",
            channel="lingyuan_study",
            role="assistant",
            content="旧版误判低落回复示例",
            action="sad",
            created_at=time_utils.to_iso_utc(t_wake + timedelta(seconds=2)),
        )

        before_sha = hashlib.sha256(ro_db.read_bytes()).hexdigest()
        replay = bench_emotion.run_replay_history(
            db_path=str(ro_db),
            user_id="owner",
            persona_id="persona_e6ed39b6",
            tz_name="Europe/Madrid",
            live_llm=False,
        )
        after_sha = hashlib.sha256(ro_db.read_bytes()).hexdigest()
        self.assertEqual(before_sha, after_sha, "Source DB MUST remain byte-identical")
        self.assertTrue(replay["prompt_cache_static_prefix_ok"])
        self.assertFalse(replay["profile_has_raw_floats"])
        self.assertIn("sleep_recovery", replay["emotion_debug"]["rules_triggered"])

        week = bench_emotion.run_simulate_week(tz_name="Europe/Madrid")
        self.assertEqual(len(week["scenarios"]), 4)
        self.assertEqual(week["scenarios"][0]["steps"][2]["after"]["label"], "轻快")
        self.assertEqual(week["scenarios"][1]["steps"][6]["after"]["label"], "低落")
        self.assertEqual(week["scenarios"][1]["steps"][7]["after"]["label"], "低落")
        self.assertIn("三天", week["scenarios"][1]["steps"][7]["profile"])
        self.assertEqual(week["scenarios"][1]["steps"][-1]["after"]["label"], "平和")
        self.assertEqual(week["scenarios"][2]["steps"][0]["after"]["label"], "平和")
        self.assertEqual(week["scenarios"][3]["steps"][-1]["after"]["label"], "平和")
        self.assertIn(
            "busy_context_perfunctory_exempt", week["scenarios"][3]["steps"][-1]["rules"]
        )


if __name__ == "__main__":
    unittest.main()
