import gc
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, sentinel

from brain import chat_store, db, llm, main, pc_tools, proactive_engine, token_tracker, webui_store
from voice_discord import bot


class ProactiveEngineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(lambda: (gc.collect(), temp.cleanup()))
        data = Path(temp.name)
        # Life and memory tables also use db.DB_PATH through db.get_conn().
        self.enterContext(patch.object(db, "DB_PATH", data / "yui.db"))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", data / "chat_history.db"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=data / "webui_config.json", ENV_PATH=data / ".env",
        ))
        self.enterContext(patch.object(pc_tools, "SCREENSHOT_DIR", data / "screenshots"))
        self.enterContext(patch.object(token_tracker, "USAGE_DIR", data / "token_usage"))
        self.enterContext(patch.object(main.process_manager, "add_log"))
        self.enterContext(patch.object(llm, "has_api_key", return_value=True))

        self.now = 1000.0
        self.enterContext(patch.object(
            proactive_engine, "time", SimpleNamespace(monotonic=lambda: self.now),
        ))
        self.engine = proactive_engine.ProactiveEngine()
        self.enterContext(patch.object(self.engine, "_screen_watch_spoke_recently", return_value=False))
        self.chime_result = {
            "should_speak": True, "topic_tag": "写代码", "message": "卡在哪个 Bug 啦？",
        }
        self.generate_chime = self.enterContext(patch.object(
            llm, "generate_proactive_chime", return_value=self.chime_result,
        ))
        self.config = {
            "life": {"enabled": False},
            "memory": {"enabled": False},
            "probe": {"screen_watch": {"sleep_mode": False}},
            "proactive": {
                "enabled": True,
                "use_vision": False,
                "dwell_sec": 30,
                "min_cooldown_sec": 60,
                "min_silence_after_chat_sec": 120,
                "max_unanswered": 2,
                "triggers": {
                    "returned_pc": True, "activity_shift": True, "deep_focus": False,
                    "scene_interest": True, "idle_impulse": False,
                },
            },
        }
        webui_store.save_config(self.config, sync_env=False)
        db.init_db()

    def test_dwell_and_activity_shift_trigger(self):
        self.engine.on_heartbeat("Code.exe", "main.py")
        self.now += 5
        self.engine.on_heartbeat("chrome.exe", "YouTube")
        self.now += 5
        self.assertEqual(self.engine.evaluate_and_chime(force=False), {"ok": False, "reason": "dwell"})
        self.generate_chime.assert_not_called()

        self.engine.on_heartbeat("Code.exe", "main.py")
        self.now += 9 * 60
        self.engine.on_heartbeat("chrome.exe", "YouTube")
        self.now += self.config["proactive"]["dwell_sec"]

        result = self.engine.evaluate_and_chime(force=False)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["trigger"], "activity_shift")
        self.assertEqual(result["scene"], "video")
        self.generate_chime.assert_called_once()
        self.assertEqual(self.generate_chime.call_args.kwargs["trigger_reason"], "activity_shift")

    def test_model_skip_writes_no_chat_message(self):
        self.generate_chime.return_value = {
            "should_speak": False, "topic_tag": "平淡切换", "message": "",
        }
        self.engine.on_heartbeat("Code.exe", "main.py")
        self.now += self.config["proactive"]["dwell_sec"]

        result = self.engine.evaluate_and_chime(force=False)

        self.assertEqual(result, {
            "ok": False, "reason": "model_skip", "trigger": "scene_interest", "topic_tag": "平淡切换",
        })
        self.generate_chime.assert_called_once()
        self.assertEqual(chat_store.get_recent_messages(), [])

    def test_chime_persists_message_backoff_and_resets_on_user_message(self):
        config = self.config["proactive"]
        self.engine.on_heartbeat("Code.exe", "main.py")
        self.now += config["dwell_sec"]

        for unanswered in range(1, config["max_unanswered"] + 1):
            result = self.engine.evaluate_and_chime(force=False)
            self.assertTrue(result["ok"], result)
            messages = chat_store.get_recent_messages()
            self.assertEqual(len(messages), unanswered)
            message = messages[-1]
            self.assertEqual(message["id"], result["message_id"])
            self.assertEqual(message["role"], "assistant")
            self.assertEqual(message["source"], "proactive")
            self.assertEqual(message["content"], self.chime_result["message"])
            self.assertEqual(message["meta"]["trigger"], "scene_interest")
            self.assertEqual(message["meta"]["topic_tag"], self.chime_result["topic_tag"])
            self.assertEqual(message["meta"]["scene"], "coding")
            self.assertEqual(self.engine.get_status()["consecutive_unanswered"], unanswered)
            self.now += config["min_cooldown_sec"]

        self.assertEqual(
            self.engine.evaluate_and_chime(force=False), {"ok": False, "reason": "unanswered_backoff"},
        )
        self.assertEqual(self.generate_chime.call_count, config["max_unanswered"])
        self.assertEqual(chat_store.get_recent_messages(), messages)

        self.engine.on_user_message()
        self.assertEqual(self.engine.get_status()["consecutive_unanswered"], 0)
        self.now += config["min_silence_after_chat_sec"]
        result = self.engine.evaluate_and_chime(force=False)
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.engine.get_status()["consecutive_unanswered"], 1)

    def test_sleep_mode_and_recent_chat_suppression_vs_force(self):
        self.engine.on_heartbeat("Code.exe", "main.py")
        self.now += self.config["proactive"]["dwell_sec"]
        screen_watch_config = self.config["probe"]["screen_watch"]
        screen_watch_config["sleep_mode"] = True
        webui_store.save_config(self.config, sync_env=False)
        self.assertEqual(self.engine.evaluate_and_chime(force=False), {"ok": False, "reason": "sleep_mode"})

        screen_watch_config["sleep_mode"] = False
        webui_store.save_config(self.config, sync_env=False)
        self.engine.on_user_message()
        self.assertEqual(self.engine.evaluate_and_chime(force=False), {"ok": False, "reason": "recent_chat"})
        self.generate_chime.assert_not_called()

        screen_watch_config["sleep_mode"] = True
        webui_store.save_config(self.config, sync_env=False)
        result = self.engine.evaluate_and_chime(force=True)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["text"], self.chime_result["message"])
        self.generate_chime.assert_called_once()
        self.assertIs(self.generate_chime.call_args.kwargs["force"], True)

    def test_main_hooks_update_proactive_engine(self):
        self.enterContext(patch.object(main, "proactive_engine", self.engine))
        self.enterContext(patch.object(main.screen_watcher, "maybe_schedule_observation"))
        evaluate = self.enterContext(patch.object(self.engine, "evaluate_and_chime"))
        summarize = self.enterContext(patch.object(llm, "summarize_activities"))
        generate_reply = self.enterContext(patch.object(
            llm, "generate_chat_reply_with_tools", return_value={"reply": "Hello!"},
        ))

        heartbeat = main.HeartbeatPayload(process_name="Code.exe", window_title="main.py")
        self.assertEqual(main.pc_heartbeat(heartbeat), {"ok": True})
        current = self.engine.get_status()["current"]
        self.assertEqual(current, {
            "process_name": "Code.exe", "window_title": "main.py", "scene": "coding",
            "started_at": self.now,
        })

        event = main.EventPayload(event="USER_RETURNED_PC", idle_seconds=600)
        self.assertEqual(main.pc_event(event), {"ok": True, "summary": ""})
        self.assertEqual(self.engine.get_status()["pending_return_away_sec"], 600)
        self.generate_chime.assert_not_called()
        generate_reply.assert_not_called()
        summarize.assert_not_called()
        evaluate.assert_not_called()

        self.assertIsNone(self.engine.get_status()["last_user_chat_at"])
        result = main.chat_endpoint(main.ChatPayload(message="Hello"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["reply"], "Hello!")
        generate_reply.assert_called_once()
        status = self.engine.get_status()
        self.assertEqual(status["last_user_chat_at"], self.now)
        self.assertEqual(status["pending_return_away_sec"], 0)
        self.generate_chime.assert_not_called()
        evaluate.assert_not_called()


class DiscordProactiveDeliveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.message = {"role": "assistant", "source": "proactive", "content": "Ready for a break?"}
        self.text_channel = SimpleNamespace(send=AsyncMock())
        self.resolve_text_channel = self.enterContext(patch.object(
            bot, "_resolve_proactive_text_channel", return_value=self.text_channel,
        ))
        self.find_voice_channel = self.enterContext(patch.object(
            bot, "find_user_voice_channel", return_value=sentinel.voice_channel,
        ))
        self.speak = self.enterContext(patch.object(bot, "speak_in_channel", return_value=True))
        self.enterContext(patch.object(bot, "TARGET_USER_ID", 123))

    async def test_delivers_proactive_message_to_text_and_voice(self):
        with patch.multiple(bot, DISCORD_PROACTIVE_TEXT=True, DISCORD_PROACTIVE_VOICE=True):
            delivered = await bot.deliver_proactive_message(self.message)

        self.assertIs(delivered, True)
        self.resolve_text_channel.assert_awaited_once_with()
        self.text_channel.send.assert_awaited_once_with(self.message["content"])
        self.find_voice_channel.assert_called_once_with(123)
        self.speak.assert_awaited_once_with(sentinel.voice_channel, self.message["content"])

    async def test_ignores_non_proactive_messages(self):
        message = {**self.message, "source": "webui"}
        with patch.multiple(bot, DISCORD_PROACTIVE_TEXT=True, DISCORD_PROACTIVE_VOICE=True):
            self.assertIs(await bot.deliver_proactive_message(message), False)

        self.resolve_text_channel.assert_not_called()
        self.text_channel.send.assert_not_called()
        self.find_voice_channel.assert_not_called()
        self.speak.assert_not_called()

    async def test_returns_false_when_both_deliveries_are_disabled(self):
        with patch.multiple(bot, DISCORD_PROACTIVE_TEXT=False, DISCORD_PROACTIVE_VOICE=False):
            self.assertIs(await bot.deliver_proactive_message(self.message), False)

        self.resolve_text_channel.assert_not_called()
        self.text_channel.send.assert_not_called()
        self.find_voice_channel.assert_not_called()
        self.speak.assert_not_called()
