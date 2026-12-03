import gc
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import bond_engine, chat_store, db, emotion_engine, llm, memory_engine
from brain import proactive_engine, time_utils, token_tracker, webui_api, webui_store


_LETTER = {
    "title": "夜深了给你留张纸条",
    "mood": "温柔",
    "content": "记得早点休息。",
}


class _BondTestCase(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(lambda: (gc.collect(), temp.cleanup()))
        data = Path(temp.name)
        self.enterContext(patch.object(db, "DB_PATH", data / "yui.db"))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", data / "chat_history.db"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=data / "webui_config.json", ENV_PATH=data / ".env",
        ))
        self.enterContext(patch.object(token_tracker, "USAGE_DIR", data / "token_usage"))
        self.now = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)
        self.enterContext(patch.object(time_utils, "now_local", side_effect=lambda: self.now))
        self.persona_id = webui_store.get_active_persona()["id"]
        db.init_db()
        chat_store.init_chat_db()
        bond_engine.init_bond_db()

    def _add_chat_message(self, created_at: datetime) -> None:
        with closing(sqlite3.connect(chat_store.CHAT_DB_PATH)) as conn, conn:
            conn.execute(
                "INSERT INTO chat_messages (role, content, created_at) VALUES (?, ?, ?)",
                ("user", "你好呀", created_at.strftime("%Y-%m-%d %H:%M:%S")),
            )


class BondEngineTests(_BondTestCase):
    def test_bond_summary_backfills_first_met_and_computes_days_and_levels(self) -> None:
        first_chat = self.now - timedelta(days=10)
        self._add_chat_message(first_chat)
        self._add_chat_message(self.now - timedelta(days=2))

        summary = bond_engine.get_bond_summary(self.persona_id, self.now)

        self.assertEqual(datetime.fromisoformat(summary["first_met_at"]).date(), first_chat.date())
        self.assertEqual(summary["companion_days"], 11)
        self.assertEqual(summary["bond_level"], 2)
        self.assertTrue(summary["bond_title"].strip())
        self.assertEqual(summary["next_milestone"]["title"], "相伴第 14 天")
        self.assertEqual(summary["next_milestone"]["days_until"], 3)

    def test_record_chat_interaction_increments_warm_moments_and_once_per_late_night(self) -> None:
        bond_engine.record_chat_interaction(
            self.persona_id,
            "谢谢你一直陪着我，每次和你一起聊天我都觉得特别开心，也很珍惜我们一起度过的时间。",
            now=self.now,
        )
        warm = bond_engine.get_bond_summary(self.persona_id, self.now)
        self.assertEqual(warm["warm_moments_count"], 1)
        self.assertEqual(warm["late_night_count"], 0)

        first_night_message = (self.now + timedelta(days=1)).replace(hour=1, minute=30)
        second_night_message = first_night_message.replace(hour=2, minute=0)
        bond_engine.record_chat_interaction(self.persona_id, "还在吗", now=first_night_message)
        first_night = bond_engine.get_bond_summary(self.persona_id, first_night_message)
        self.assertEqual(first_night["late_night_count"], 1)

        bond_engine.record_chat_interaction(self.persona_id, "我还醒着", now=second_night_message)
        same_night = bond_engine.get_bond_summary(self.persona_id, second_night_message)
        self.assertEqual(same_night["late_night_count"], 1)
        self.assertEqual(same_night["warm_moments_count"], 1)

    def test_letters_crud_and_generate_with_mocked_llm(self) -> None:
        self.assertEqual(bond_engine.list_letters(self.persona_id), [])
        self.assertEqual(bond_engine.get_unread_letter_count(self.persona_id), 0)

        letter = bond_engine.add_letter(
            self.persona_id, title="午后纸条", mood="开心", content="今天聊得很开心。",
        )
        self.assertEqual([item["id"] for item in bond_engine.list_letters(self.persona_id)],
                         [letter["id"]])
        self.assertEqual(bond_engine.get_unread_letter_count(self.persona_id), 1)

        bond_engine.mark_letter_read(letter["id"])
        self.assertEqual(bond_engine.get_unread_letter_count(self.persona_id), 0)
        self.assertEqual(len(bond_engine.list_letters(self.persona_id)), 1)

        bond_engine.delete_letter(letter["id"])
        self.assertEqual(bond_engine.list_letters(self.persona_id), [])

        with patch.object(llm, "generate_bond_letter", return_value=_LETTER) as generate_letter:
            generated = bond_engine.generate_and_save_letter(webui_store.get_active_persona())

        generate_letter.assert_called_once()
        self.assertEqual({key: generated[key] for key in _LETTER}, _LETTER)
        self.assertEqual([item["id"] for item in bond_engine.list_letters(self.persona_id)],
                         [generated["id"]])
        self.assertEqual(bond_engine.get_unread_letter_count(self.persona_id), 1)

    def test_milestones_crud_and_upcoming_calculation(self) -> None:
        yearly = bond_engine.add_milestone(
            self.persona_id, title="一起看海纪念日", date_str="12-03", recurring="yearly",
        )
        once = bond_engine.add_milestone(
            self.persona_id, title="旅行出发", date_str="2026-12-05", recurring="once",
        )
        with self.assertRaises(ValueError):
            bond_engine.add_milestone(
                self.persona_id, title="无效日期", date_str="2026-02-30", recurring="once",
            )

        milestones = {item["id"]: item for item in bond_engine.list_milestones(
            self.persona_id, self.now,
        )}
        self.assertEqual(set(milestones), {yearly["id"], once["id"]})
        self.assertEqual(milestones[yearly["id"]]["days_until"], 0)
        self.assertIs(milestones[yearly["id"]]["is_today"], True)
        self.assertEqual(milestones[once["id"]]["days_until"], 2)
        self.assertIs(milestones[once["id"]]["is_today"], False)
        upcoming = bond_engine.get_upcoming_milestones(self.persona_id, now=self.now)
        self.assertEqual([item["id"] for item in upcoming], [yearly["id"], once["id"]])

        bond_engine.delete_milestone(yearly["id"])
        remaining = bond_engine.get_upcoming_milestones(self.persona_id, now=self.now)
        self.assertEqual([item["id"] for item in remaining], [once["id"]])

    def test_daily_ritual_slot_requires_chat_history_and_deduplicates(self) -> None:
        morning = self.now.replace(hour=8, minute=0)
        evening = self.now.replace(hour=22, minute=35)
        anniversary = morning + timedelta(days=1)
        bond_engine.add_milestone(
            self.persona_id, title="特别的一天", date_str=anniversary.date().isoformat(),
            recurring="once",
        )
        self.assertIsNone(bond_engine.check_daily_ritual_slot(self.persona_id, morning))

        self._add_chat_message(morning - timedelta(days=10))
        for now, slot in ((morning, "morning"), (evening, "evening"), (anniversary, "milestone")):
            with self.subTest(slot=slot):
                ritual = bond_engine.check_daily_ritual_slot(self.persona_id, now)
                self.assertIsNotNone(ritual)
                self.assertEqual(ritual["slot"], slot)
                bond_engine.mark_ritual_sent(self.persona_id, slot, now)
                self.assertIsNone(bond_engine.check_daily_ritual_slot(self.persona_id, now))

    def test_care_followup_picks_aged_promise_and_skips_recent_mentions(self) -> None:
        promise = memory_engine.create_memory(
            self.persona_id, "说好要一起整理旅行照片", category="promise",
            keywords=["旅行照片"], importance=0.9, now=self.now - timedelta(hours=8),
        )
        event = memory_engine.create_memory(
            self.persona_id, "周末约了牙医复诊", category="event",
            keywords=["牙医复诊"], importance=0.7, now=self.now - timedelta(hours=6),
        )
        candidate = bond_engine.pick_care_followup_candidate(
            self.persona_id, recent_history=[], now=self.now,
        )
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["id"], promise["id"])

        recent_history = [{"role": "user", "content": promise["content"]}]
        candidate = bond_engine.pick_care_followup_candidate(
            self.persona_id, recent_history=recent_history, now=self.now,
        )
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["id"], event["id"])

        bond_engine.mark_memory_followed_up(self.persona_id, promise["id"], self.now)
        bond_engine.mark_memory_followed_up(self.persona_id, event["id"], self.now)
        self.assertIsNone(bond_engine.pick_care_followup_candidate(
            self.persona_id, recent_history=[], now=self.now,
        ))

    def test_format_bond_context_block_includes_days_milestone_and_recent_letter(self) -> None:
        self._add_chat_message(self.now - timedelta(days=10))
        bond_engine.add_milestone(
            self.persona_id, title="一起看海", date_str="2026-12-04", recurring="once",
        )
        bond_engine.add_letter(self.persona_id, **_LETTER)

        context = bond_engine.format_bond_context_block(self.persona_id, self.now)

        self.assertRegex(context, r"11\s*天")
        self.assertIn("一起看海", context)
        self.assertIn(_LETTER["title"], context)


class UserEmpathyTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(lambda: (gc.collect(), temp.cleanup()))
        self.enterContext(patch.object(db, "DB_PATH", Path(temp.name) / "yui.db"))
        self.now = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)

    def test_detect_user_mood_classifies_emotional_states(self) -> None:
        for message, expected_mood, needs_care in (
            ("我好累，感觉不到爱和感动", "vulnerable", True),
            ("加班到头疼累死了", "tired", True),
            ("好想你，抱抱", "missing", True),
            ("太棒了终于搞定了", "happy", False),
            ("明天天气怎么样", "neutral", False),
        ):
            with self.subTest(message=message):
                detected = emotion_engine.detect_user_mood(message, now=self.now)
                self.assertEqual(detected["mood"], expected_mood)
                self.assertIs(detected["needs_care"], needs_care)
                self.assertEqual(bool(detected["cues"]), expected_mood != "neutral")

    def test_format_user_empathy_block_for_care_vs_neutral(self) -> None:
        for mood, guidance in (
            ("vulnerable", "温柔"),
            ("tired", "歇一歇"),
            ("missing", "陪着"),
            ("happy", "庆祝"),
        ):
            with self.subTest(mood=mood):
                context = emotion_engine.format_user_empathy_block({"mood": mood})
                self.assertIn(guidance, context)

        self.assertEqual(emotion_engine.format_user_empathy_block({"mood": "neutral"}), "")

    def test_heartfelt_message_gently_raises_affection_without_altering_short_neutral(self) -> None:
        neutral = emotion_engine.on_user_message("yui", "在吗", now=self.now)
        heartfelt = emotion_engine.on_user_message(
            "yui", "我今天心里很难受，感觉孤零零的", now=self.now,
        )

        self.assertEqual(neutral["affection"], 60.0)
        self.assertGreater(heartfelt["affection"], neutral["affection"])


class BondApiAndProactiveTests(_BondTestCase):
    def test_bond_routes_manage_letters_and_milestones_and_expose_status(self) -> None:
        app = FastAPI()
        app.include_router(webui_api.router)
        client = self.enterContext(TestClient(app))
        self._add_chat_message(self.now - timedelta(days=10))
        self.enterContext(patch.object(llm, "has_api_key", return_value=True))
        generate_letter = self.enterContext(patch.object(
            llm, "generate_bond_letter", return_value=_LETTER,
        ))

        response = client.get("/api/bond")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["summary"]["companion_days"], 11)

        response = client.post("/api/bond/letters/generate", json={})
        self.assertEqual(response.status_code, 200, response.text)
        letter = response.json()["letter"]
        self.assertEqual(letter["title"], _LETTER["title"])
        self.assertEqual(letter["content"], _LETTER["content"])
        generate_letter.assert_called_once()

        letter_url = f"/api/bond/letters/{letter['id']}"
        response = client.post(f"{letter_url}/read")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(bond_engine.get_unread_letter_count(self.persona_id), 0)
        response = client.delete(letter_url)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(bond_engine.list_letters(self.persona_id), [])

        response = client.post("/api/bond/milestones", json={
            "title": "一起看海", "date": "12-05", "repeat": "yearly",
        })
        self.assertEqual(response.status_code, 200, response.text)
        milestone = response.json()["milestone"]
        self.assertEqual(milestone["title"], "一起看海")

        response = client.delete(f"/api/bond/milestones/{milestone['id']}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(bond_engine.list_milestones(self.persona_id), [])

        response = client.get("/api/status")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["bond_summary"]["companion_days"], 11)

    def _prepare_proactive_engine(self, trigger: str, *, memory_enabled: bool = False):
        config = {
            "life": {"enabled": False},
            "memory": {"enabled": memory_enabled},
            "probe": {"screen_watch": {"sleep_mode": False}},
            "proactive": {
                "enabled": True,
                "use_vision": False,
                "triggers": {
                    "returned_pc": False,
                    "activity_shift": False,
                    "deep_focus": False,
                    "scene_interest": False,
                    "idle_impulse": False,
                    "daily_ritual": trigger == "daily_ritual",
                    "memory_followup": trigger == "memory_followup",
                },
            },
        }
        webui_store.save_config(config, sync_env=False)
        self._add_chat_message(self.now - timedelta(hours=8))
        db.set_user_returned(db.to_iso_utc(self.now - timedelta(hours=1)))
        self.enterContext(patch.object(llm, "has_api_key", return_value=True))
        self.enterContext(patch.object(webui_api.process_manager, "add_log"))
        self.enterContext(patch.object(webui_api.screen_watcher, "get_status", return_value={
            "global_cooldown_remaining_sec": 0, "last_observation": {},
        }))

        self.monotonic = 1000.0
        self.enterContext(patch.object(
            proactive_engine, "time", SimpleNamespace(monotonic=lambda: self.monotonic),
        ))
        engine = proactive_engine.ProactiveEngine()
        engine.on_heartbeat("Code.exe", "main.py")
        self.monotonic += 3600
        return engine

    def test_daily_ritual_marks_slot_only_when_proactive_chime_speaks(self) -> None:
        self.now = self.now.replace(hour=8)
        engine = self._prepare_proactive_engine("daily_ritual")
        mark_sent = self.enterContext(patch.object(
            bond_engine, "mark_ritual_sent", wraps=bond_engine.mark_ritual_sent,
        ))
        generate_chime = self.enterContext(patch.object(
            llm, "generate_proactive_chime", side_effect=[
                {"should_speak": False, "topic_tag": "早安", "message": ""},
                {"should_speak": True, "topic_tag": "早安", "message": "早上好呀。"},
            ],
        ))

        skipped = engine.evaluate_and_chime()
        self.assertEqual(skipped["reason"], "model_skip", skipped)
        self.assertEqual(skipped["trigger"], "daily_ritual")
        mark_sent.assert_not_called()

        self.monotonic += webui_store.get_proactive_config()["min_cooldown_sec"]
        result = engine.evaluate_and_chime()

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["trigger"], "daily_ritual")
        self.assertEqual(result["text"], "早上好呀。")
        self.assertEqual(generate_chime.call_args.kwargs["trigger_reason"], "daily_ritual")
        mark_sent.assert_called_once()
        self.assertIsNone(bond_engine.check_daily_ritual_slot(self.persona_id, self.now))

    def test_memory_followup_marks_memory_when_proactive_chime_speaks(self) -> None:
        engine = self._prepare_proactive_engine("memory_followup", memory_enabled=True)
        memory_engine.create_memory(
            self.persona_id, "说好要一起整理旅行照片", category="promise",
            keywords=["旅行照片"], now=self.now - timedelta(hours=7),
        )
        mark_followed_up = self.enterContext(patch.object(
            bond_engine, "mark_memory_followed_up", wraps=bond_engine.mark_memory_followed_up,
        ))
        generate_chime = self.enterContext(patch.object(
            llm, "generate_proactive_chime", return_value={
                "should_speak": True, "topic_tag": "旅行照片", "message": "照片整理得怎么样啦？",
            },
        ))

        result = engine.evaluate_and_chime()

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["trigger"], "memory_followup")
        self.assertEqual(result["text"], "照片整理得怎么样啦？")
        self.assertEqual(generate_chime.call_args.kwargs["trigger_reason"], "memory_followup")
        mark_followed_up.assert_called_once()
        self.assertIsNone(bond_engine.pick_care_followup_candidate(
            self.persona_id, recent_history=[], now=self.now,
        ))
