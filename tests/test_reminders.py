import gc
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, sentinel

from fastapi import HTTPException

from brain import chat_store, db, llm, pc_agent, reminder_engine, token_tracker
from brain import webui_api, webui_store


def isolate_reminder_storage(test: unittest.TestCase) -> None:
    temp = tempfile.TemporaryDirectory()
    test.addCleanup(lambda: (gc.collect(), temp.cleanup()))
    data = Path(temp.name)
    test.enterContext(patch.object(reminder_engine, "REMINDER_DB_PATH", data / "reminders.db"))
    test.enterContext(patch.object(chat_store, "CHAT_DB_PATH", data / "chat_history.db"))
    test.enterContext(patch.object(db, "DB_PATH", data / "yui.db"))
    test.enterContext(patch.multiple(
        webui_store, CONFIG_PATH=data / "webui_config.json", ENV_PATH=data / ".env",
    ))
    test.enterContext(patch.object(token_tracker, "USAGE_DIR", data / "token_usage"))
    test.enterContext(patch.object(reminder_engine.process_manager, "add_log"))


class ReminderEngineTests(unittest.TestCase):
    def setUp(self):
        isolate_reminder_storage(self)
        self.has_api_key = self.enterContext(patch.object(llm, "has_api_key", return_value=False))

    def test_parse_due_at_delay_explicit_and_hhmm_rollover(self):
        now = datetime(2026, 12, 2, 22, 0, 0)
        self.assertEqual(
            reminder_engine.parse_due_at(delay_minutes=15, now=now),
            datetime(2026, 12, 2, 22, 15),
        )
        for due_at, expected in (
            ("2026-12-02 22:30", datetime(2026, 12, 2, 22, 30)),
            ("2026-12-02T22:30", datetime(2026, 12, 2, 22, 30)),
            ("21:00", datetime(2026, 12, 3, 21, 0)),
            ("23:00", datetime(2026, 12, 2, 23, 0)),
        ):
            with self.subTest(due_at=due_at):
                self.assertEqual(reminder_engine.parse_due_at(due_at=due_at, now=now), expected)

        for due_at in ("", "tomorrow", "25:00", "2026-02-30 22:30"):
            with self.subTest(due_at=due_at), self.assertRaises(ValueError):
                reminder_engine.parse_due_at(due_at=due_at, now=now)
        for delay_minutes in (0, -1, float("nan"), float("inf"), 525601):
            with self.subTest(delay_minutes=delay_minutes), self.assertRaises(ValueError):
                reminder_engine.parse_due_at(delay_minutes=delay_minutes, now=now)

    def test_one_shot_reminder_fires_with_llm_fallback_and_no_double_fire(self):
        reminder = reminder_engine.create_reminder(
            title="喝水", due_at="2026-12-02 22:00", now=datetime(2026, 12, 2, 21, 45),
        )
        self.assertEqual(reminder["status"], "pending")
        now = datetime(2026, 12, 2, 22, 5)
        self.has_api_key.return_value = True

        with patch.object(llm, "generate_reminder_message", side_effect=RuntimeError("offline")) as generate:
            fired = reminder_engine.fire_due_reminders(now=now)
            self.assertEqual(reminder_engine.fire_due_reminders(now=now), [])

        generate.assert_called_once_with(reminder, [])
        [message] = chat_store.get_recent_messages()
        expected_text = "时间到啦，记得喝水哦～"
        self.assertEqual(fired, [{"reminder": reminder, "text": expected_text, "message_id": message["id"]}])
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(message["source"], "reminder")
        self.assertEqual(message["content"], expected_text)
        self.assertEqual(message["meta"]["reminder_id"], reminder["id"])
        self.assertEqual(reminder_engine.list_reminders(), [])
        self.assertEqual(reminder_engine.list_reminders(status="fired"), [
            {**reminder, "status": "fired", "fired_at": "2026-12-02 22:05:00"},
        ])

    def test_repeating_daily_weekdays_and_weekly_advance_without_double_fire(self):
        now = datetime(2026, 12, 4, 22, 5)  # Friday
        created_at = datetime(2026, 11, 19, 12)
        cases = (
            ("daily", "2026-12-02 22:00", "2026-12-05 22:00:00"),
            ("weekdays", "2026-12-04 22:00", "2026-12-07 22:00:00"),
            ("weekly", "2026-11-20 22:00", "2026-12-11 22:00:00"),
        )
        reminders = {
            rule: reminder_engine.create_reminder(rule, due_at=due_at, repeat_rule=rule, now=created_at)
            for rule, due_at, _ in cases
        }

        fired = reminder_engine.fire_due_reminders(now=now)

        self.assertCountEqual([row["reminder"]["id"] for row in fired], [row["id"] for row in reminders.values()])
        pending = {row["id"]: row for row in reminder_engine.list_reminders(status="all")}
        for rule, _, expected_due in cases:
            with self.subTest(repeat_rule=rule):
                row = pending[reminders[rule]["id"]]
                self.assertEqual(row["status"], "pending")
                self.assertEqual(row["due_at"], expected_due)
                self.assertGreater(datetime.fromisoformat(row["due_at"]), now)
                self.assertEqual(row["fired_at"], "2026-12-04 22:05:00")
        self.assertEqual(reminder_engine.fire_due_reminders(now=now), [])
        self.assertCountEqual(
            [(message["source"], message["meta"]["reminder_id"]) for message in chat_store.get_recent_messages()],
            [("reminder", reminder["id"]) for reminder in reminders.values()],
        )

    def test_cancel_and_delete_reminder(self):
        reminder = reminder_engine.create_reminder(
            title="休息", due_at="2026-12-02 22:00", now=datetime(2026, 12, 2, 21, 45),
        )
        reminder_id = reminder["id"]
        cancelled = reminder_engine.cancel_reminder(reminder_id)
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(reminder_engine.list_reminders(status="cancelled"), [cancelled])
        self.assertEqual(reminder_engine.fire_due_reminders(now=datetime(2026, 12, 2, 22, 5)), [])
        self.assertEqual(chat_store.get_recent_messages(), [])
        self.assertIs(reminder_engine.delete_reminder(reminder_id), True)
        self.assertIs(reminder_engine.delete_reminder(reminder_id), False)
        self.assertEqual(reminder_engine.list_reminders(status="all"), [])


class ReminderToolsAndDeliveryTests(unittest.TestCase):
    def setUp(self):
        isolate_reminder_storage(self)

    def test_reminder_tools_execute_immediately_in_tiered_mode(self):
        webui_store.save_config({
            "agent": {"enabled": True, "auth_mode": "tiered", "groups": {"system": True}},
        }, sync_env=False)
        created = pc_agent.handle_tool_call("yui_create_reminder", {"title": "喝水", "delay_minutes": 15})
        self.assertEqual(created["status"], "executed", created)
        reminder = created["result"]["reminder"]
        self.assertEqual(reminder["title"], "喝水")
        self.assertEqual(reminder["status"], "pending")

        listed = pc_agent.handle_tool_call("yui_list_reminders", {})
        self.assertEqual(listed["status"], "executed", listed)
        self.assertEqual(listed["result"]["reminders"], [reminder])

        cancelled = pc_agent.handle_tool_call("yui_cancel_reminder", {"reminder_id": reminder["id"]})
        self.assertEqual(cancelled["status"], "executed", cancelled)
        self.assertEqual(cancelled["result"]["reminder"], {**reminder, "status": "cancelled"})
        self.assertEqual(reminder_engine.list_reminders(), [])
        for result in (created, listed, cancelled):
            self.assertTrue(result["ok"])
            self.assertNotIn("pending_action", result)
            self.assertEqual(pc_agent.get_action(result["action_id"])["risk"], "safe")

    def test_webui_reminder_lifecycle(self):
        payload = webui_api.ReminderCreatePayload(title="喝水", due_at="2026-12-02T22:30", note="一杯水")
        created = webui_api.api_create_reminder(payload)
        self.assertTrue(created["ok"])
        reminder = created["reminder"]
        reminder_id = reminder["id"]
        self.assertEqual(reminder["source"], "webui")
        self.assertEqual(reminder["due_at"], "2026-12-02 22:30:00")
        self.assertEqual(reminder["note"], "一杯水")
        self.assertEqual(reminder["status"], "pending")
        self.assertEqual(webui_api.api_list_reminders(), {"reminders": [reminder]})

        cancelled = {**reminder, "status": "cancelled"}
        self.assertEqual(webui_api.api_cancel_reminder(reminder_id), {"ok": True, "reminder": cancelled})
        self.assertEqual(webui_api.api_list_reminders(), {"reminders": []})
        self.assertEqual(webui_api.api_list_reminders(status="cancelled"), {"reminders": [cancelled]})
        self.assertEqual(webui_api.api_delete_reminder(reminder_id), {"ok": True})
        self.assertEqual(webui_api.api_list_reminders(status="all"), {"reminders": []})

    def test_webui_reports_invalid_and_missing_reminders(self):
        payload = webui_api.ReminderCreatePayload(title="喝水", due_at="invalid")
        with self.assertRaises(HTTPException) as invalid:
            webui_api.api_create_reminder(payload)
        self.assertEqual(invalid.exception.status_code, 400)

        for handler in (webui_api.api_cancel_reminder, webui_api.api_delete_reminder):
            with self.subTest(handler=handler.__name__):
                with self.assertRaises(HTTPException) as missing:
                    handler(1)
                self.assertEqual(missing.exception.status_code, 404)


class ReminderDiscordTests(unittest.IsolatedAsyncioTestCase):
    """Exercise reminder delivery through the source check added in Batch 3A."""

    async def test_delivers_reminder_to_text_and_voice(self):
        from voice_discord import bot

        message = {"role": "assistant", "source": "reminder", "content": "记得喝水", "meta": {}}
        text_channel = SimpleNamespace(send=AsyncMock())
        with (
            patch.multiple(bot, TARGET_USER_ID=123, DISCORD_PROACTIVE_TEXT=True, DISCORD_PROACTIVE_VOICE=True),
            patch.object(bot, "_resolve_proactive_text_channel", return_value=text_channel) as resolve_text,
            patch.object(bot, "find_user_voice_channel", return_value=sentinel.voice_channel) as find_voice,
            patch.object(bot, "speak_in_channel", return_value=True) as speak,
        ):
            delivered = await bot.deliver_proactive_message(message)

        self.assertIs(delivered, True)
        resolve_text.assert_awaited_once_with()
        text_channel.send.assert_awaited_once_with("记得喝水")
        find_voice.assert_called_once_with(123)
        speak.assert_awaited_once_with(sentinel.voice_channel, "记得喝水")
