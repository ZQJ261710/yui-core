import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from brain import db, emotion_engine


class EmotionEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        db_path = Path(temp_dir.name) / "emotion.sqlite3"
        db_patch = patch.object(db, "DB_PATH", db_path)
        db_patch.start()
        self.addCleanup(db_patch.stop)
        self.daytime = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)

    def test_default_state_is_saved_per_persona(self) -> None:
        state = emotion_engine.get_emotion_state("yui", self.daytime)

        self.assertEqual(state["persona_id"], "yui")
        self.assertEqual(state["energy"], 78.0)
        self.assertEqual(state["mood_score"], 25.0)
        self.assertEqual(state["annoyance"], 0.0)
        self.assertEqual(state["loneliness"], 15.0)
        self.assertEqual(state["affection"], 60.0)
        self.assertEqual(state["last_reason"], "")
        self.assertEqual(state["energy_label"], "精力充沛")
        self.assertEqual(state["emotion_label"], "平静")
        self.assertEqual(db.parse_iso_utc(state["updated_at"]), self.daytime)
        self.assertEqual(emotion_engine.get_emotion_state("yui", self.daytime), state)

    def test_circadian_energy_drops_at_night_and_stays_high_in_daylight(self) -> None:
        night_start = self.daytime.replace(hour=2, minute=30)
        rested = emotion_engine.get_emotion_state("night", night_start)
        overnight = night_start + timedelta(hours=2)
        sleepy = emotion_engine.get_emotion_state("night", overnight)
        self.assertLess(sleepy["energy"], rested["energy"])
        self.assertLessEqual(sleepy["energy"], 32.0)
        self.assertEqual(sleepy["energy_label"], "很困想睡")
        self.assertEqual(sleepy["emotion_label"], "犯困迷糊")
        self.assertEqual(db.parse_iso_utc(sleepy["updated_at"]), overnight)
        self.assertLess(sleepy["loneliness"], 20.0)

        night_reply = emotion_engine.on_user_message("night", "在吗", overnight)
        self.assertAlmostEqual(night_reply["energy"], sleepy["energy"] - 4.5)
        context = emotion_engine.format_emotion_context_block(night_reply, overnight)
        self.assertIn("很困想睡", context)
        self.assertIn("犯困迷糊", context)
        self.assertIn("夜已经很深了", context)
        self.assertIn("打个哈欠", context)
        self.assertIn("催你早点睡", context)

        emotion_engine.get_emotion_state("day", self.daytime - timedelta(hours=3))
        energetic = emotion_engine.get_emotion_state("day", self.daytime)
        self.assertGreaterEqual(energetic["energy"], 78.0)
        self.assertEqual(energetic["energy_label"], "精力充沛")
        day_reply = emotion_engine.on_user_message("day", "在吗", self.daytime)
        self.assertAlmostEqual(day_reply["energy"], energetic["energy"] - 1.2)

    def test_read_refreshes_only_after_two_minutes(self) -> None:
        state = emotion_engine.get_emotion_state("yui", self.daytime)
        at_threshold = self.daytime + timedelta(minutes=2)
        self.assertEqual(emotion_engine.get_emotion_state("yui", at_threshold), state)

        after_threshold = at_threshold + timedelta(seconds=1)
        refreshed = emotion_engine.get_emotion_state("yui", after_threshold)
        self.assertGreater(refreshed["energy"], state["energy"])
        self.assertEqual(db.parse_iso_utc(refreshed["updated_at"]), after_threshold)
        self.assertEqual(emotion_engine.get_emotion_state("yui", after_threshold), refreshed)

    def test_angry_state_survives_neutral_message_until_apology(self) -> None:
        baseline = emotion_engine.get_emotion_state("yui", self.daytime)
        offended = emotion_engine.on_user_message("yui", "闭嘴", self.daytime)
        self.assertGreater(offended["annoyance"], baseline["annoyance"])
        self.assertLess(offended["mood_score"], baseline["mood_score"])
        self.assertEqual(offended["emotion_label"], "有点小脾气")
        self.assertEqual(offended["mood_score"], 5.0)
        self.assertEqual(offended["affection"], 58.0)

        angry = emotion_engine.on_user_message("yui", "SHUT UP", self.daytime)
        self.assertGreaterEqual(angry["annoyance"], 50.0)
        self.assertEqual(angry["emotion_label"], "正在生气")

        later = self.daytime + timedelta(minutes=1)
        neutral = emotion_engine.on_user_message("yui", "今天周几？", later)
        self.assertAlmostEqual(neutral["annoyance"], angry["annoyance"] - 16.0 / 60.0)
        self.assertEqual(neutral["emotion_label"], "正在生气")
        self.assertEqual(neutral["last_reason"], angry["last_reason"])
        self.assertEqual(emotion_engine.get_emotion_state("yui", later), neutral)
        context = emotion_engine.format_emotion_context_block(neutral, later)
        self.assertIn("正在生气", context)
        self.assertIn(neutral["last_reason"], context)
        self.assertIn("冷淡", context)
        self.assertIn("不要一秒原谅", context)

        soothed = emotion_engine.on_user_message("yui", "对不起别生气了", later)
        self.assertGreater(neutral["annoyance"] - soothed["annoyance"], 30.0)
        self.assertLess(soothed["annoyance"], 22.0)
        self.assertEqual(soothed["emotion_label"], "平静")
        self.assertGreater(soothed["mood_score"], neutral["mood_score"])
        self.assertEqual(soothed["affection"], neutral["affection"] + 2.5)
        self.assertIn("道歉", soothed["last_reason"])

    def test_unanswered_messages_accumulate(self) -> None:
        unanswered = emotion_engine.on_proactive_unanswered("yui", now=self.daytime)
        self.assertEqual(unanswered["loneliness"], 27.0)
        self.assertEqual(unanswered["annoyance"], 7.0)
        self.assertEqual(unanswered["mood_score"], 20.0)
        self.assertEqual(unanswered["last_reason"], "刚才主动搭话没收到回复，有点被冷落")

        repeated = emotion_engine.on_proactive_unanswered("yui", count=3, now=self.daytime)
        self.assertEqual(repeated["loneliness"], 63.0)
        self.assertEqual(repeated["annoyance"], 28.0)
        self.assertEqual(repeated["emotion_label"], "有点小脾气")
        self.assertEqual(emotion_engine.get_emotion_state("yui", self.daytime), repeated)

    def test_daytime_silence_builds_loneliness_and_chat_relieves_it(self) -> None:
        emotion_engine.get_emotion_state("yui", self.daytime)
        evening = self.daytime + timedelta(hours=7)
        lonely = emotion_engine.get_emotion_state("yui", evening)
        self.assertEqual(lonely["loneliness"], 71.0)
        self.assertEqual(lonely["emotion_label"], "有点想你")
        context = emotion_engine.format_emotion_context_block(lonely, evening)
        self.assertIn("有点想你", context)
        self.assertIn("多陪我一会儿", context)

        next_day = self.daytime + timedelta(days=1)
        quiet = emotion_engine.get_emotion_state("yui", next_day)
        self.assertEqual(quiet["loneliness"], 85.0)
        reply = emotion_engine.on_user_message("yui", "我回来了", next_day)
        self.assertEqual(reply["loneliness"], 50.0)
        self.assertEqual(reply["emotion_label"], "平静")

    def test_reset_restores_one_persona_or_all(self) -> None:
        baselines = {}
        changed_states = {}
        for persona_id in ("yui", "other"):
            baselines[persona_id] = emotion_engine.get_emotion_state(persona_id, self.daytime)
            emotion_engine.on_user_message(persona_id, "烦死了", self.daytime)
            emotion_engine.on_proactive_unanswered(persona_id, now=self.daytime)
            changed_states[persona_id] = emotion_engine.on_user_message(
                persona_id, "今天周几？", self.daytime
            )
            self.assertEqual(changed_states[persona_id]["emotion_label"], "有点小脾气")

        emotion_engine.reset_emotion_state("yui")
        yui = emotion_engine.get_emotion_state("yui", self.daytime)
        other = emotion_engine.get_emotion_state("other", self.daytime)
        self.assertEqual(yui, baselines["yui"])
        self.assertEqual(other, changed_states["other"])

        emotion_engine.reset_emotion_state()
        other = emotion_engine.get_emotion_state("other", self.daytime)
        self.assertEqual(other, baselines["other"])
