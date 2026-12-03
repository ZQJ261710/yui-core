import gc
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, sentinel

from brain import chat_store, db, llm, main, pc_tools, proactive_engine, token_tracker, webui_store
from voice_discord import bot


class ProactiveHistoryTests(unittest.TestCase):
    def test_proactive_and_reminder_turns_keep_their_own_context(self):
        for source in ("proactive", "screen_watch"):
            with self.subTest(source=source):
                history = [
                    {"role": "user", "source": "live2d", "content": "早呀",
                     "created_at": "2026-01-15 09:00:00"},
                    {"role": "assistant", "source": "live2d", "content": "早上好",
                     "created_at": "2026-01-15 09:01:00"},
                    {"role": "assistant", "source": source, "content": "卡在哪个 Bug 啦？",
                     "created_at": "2026-01-15 09:31:00",
                     "meta": {"window_title": " main.py ", "topic_tag": " 写代码 ",
                              "attachments": [{"type": "image"}]}},
                    {"role": "assistant", "source": "reminder", "content": "该喝水啦",
                     "created_at": "2026-01-15 09:32:00", "meta": {"title": " 喝水 "}},
                    {"role": "user", "source": "discord", "content": "喝过了",
                     "created_at": "2026-01-15 09:33:00"},
                ]

                self.assertEqual(llm._build_history_messages(history), [
                    {"role": "user", "content": "[01-15 09:00 · 海边小屋]\n早呀"},
                    {"role": "assistant", "content": "早上好"},
                    {"role": "user",
                     "content": "[01-15 09:31 | 距上条已过 30 分钟 · 主动看屏搭话] "
                                "你刚才看过用户的屏幕画面并附带发送了截图"
                                "（窗口：「main.py」，主题：写代码），于是主动对用户说："},
                    {"role": "assistant", "content": "卡在哪个 Bug 啦？"},
                    {"role": "user",
                     "content": "[01-15 09:32 · 定时提醒触发] 定时提醒「喝水」到点触发，你主动提醒用户："},
                    {"role": "assistant", "content": "该喝水啦"},
                    {"role": "user", "content": "[01-15 09:33 · Discord]\n喝过了"},
                ])

    def test_proactive_history_without_optional_metadata(self):
        for source, expected in (
            ("proactive", "[主动搭话] 你注意到了用户当下的状态，于是主动对用户说："),
            ("screen_watch", "[主动看屏搭话] 你刚才看过用户的屏幕画面，于是主动对用户说："),
            ("reminder", "[定时提醒触发] 定时提醒到点触发，你主动提醒用户："),
        ):
            with self.subTest(source=source):
                self.assertEqual(llm._build_history_messages([
                    {"role": "assistant", "source": source, "content": "嘿"},
                ]), [
                    {"role": "user", "content": expected},
                    {"role": "assistant", "content": "嘿"},
                ])

    def test_user_source_labels(self):
        for source, label in (
            ("discord", "Discord"),
            ("webui", "WebUI"),
            ("live2d", "海边小屋"),
            ("live2d_voice", "海边小屋语音"),
            ("ptt", "桌面语音"),
            ("voice_web", "网页语音"),
        ):
            with self.subTest(source=source):
                self.assertEqual(llm._build_history_messages([
                    {"role": "user", "source": source, "content": "你好",
                     "created_at": "2026-01-15 09:00:00"},
                ]), [{"role": "user", "content": f"[01-15 09:00 · {label}]\n你好"}])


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
        self.now += 4 * 60
        self.engine.on_heartbeat("Code.exe", "other project")
        self.assertIsNone(self.engine.get_status()["pending_shift"])
        self.now += 5 * 60
        self.engine.on_heartbeat("chrome.exe", "YouTube")
        self.assertEqual(self.engine.get_status()["prev_focused"]["duration_sec"], 9 * 60)
        self.assertEqual(self.engine.evaluate_and_chime(force=False)["reason"], "dwell")
        self.now += 5
        self.engine.on_heartbeat("chrome.exe", "New tab | YouTube")
        self.now += self.config["proactive"]["dwell_sec"] - 5
        self.assertEqual(self.engine.evaluate_and_chime(force=False)["reason"], "dwell")
        self.now += 5

        result = self.engine.evaluate_and_chime(force=False)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["trigger"], "activity_shift")
        self.assertEqual(result["scene"], "video")
        self.generate_chime.assert_called_once()
        self.assertEqual(self.generate_chime.call_args.kwargs["trigger_reason"], "activity_shift")

    def test_switching_coding_projects_does_not_trigger_a_chime(self):
        self.config["proactive"]["triggers"]["idle_impulse"] = True
        webui_store.save_config(self.config, sync_env=False)
        self.engine.on_heartbeat("Code.exe", "proj-A")
        self.now += 1800
        self.engine.on_heartbeat("Code.exe", "proj-B")
        self.now += 59

        self.assertEqual(self.engine.evaluate_and_chime(), {"ok": False, "reason": "dwell"})
        self.generate_chime.assert_not_called()
        self.assertEqual(chat_store.get_recent_messages(), [])

    def test_scene_interest_chimes_once_during_the_same_video_scene(self):
        self.engine.on_heartbeat("chrome.exe", "YouTube")
        self.now += 59
        self.assertEqual(self.engine.evaluate_and_chime(), {"ok": False, "reason": "dwell"})
        self.now += 1

        result = self.engine.evaluate_and_chime()

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["trigger"], "scene_interest")
        self.assertEqual(result["scene"], "video")
        self.engine.on_heartbeat("chrome.exe", "Another video | YouTube")
        self.now += self.config["proactive"]["min_cooldown_sec"]
        self.assertEqual(self.engine.evaluate_and_chime(), {"ok": False, "reason": "dwell"})
        self.generate_chime.assert_called_once()
        self.assertEqual(len(chat_store.get_recent_messages()), 1)

    def test_model_skip_writes_no_chat_message(self):
        self.generate_chime.return_value = {
            "should_speak": False, "topic_tag": "平淡切换", "message": "",
        }
        self.engine.on_heartbeat("chrome.exe", "YouTube")
        self.now += 59
        self.assertEqual(self.engine.evaluate_and_chime()["reason"], "dwell")
        self.now += 1

        result = self.engine.evaluate_and_chime(force=False)

        self.assertEqual(result, {
            "ok": False, "reason": "model_skip", "trigger": "scene_interest", "topic_tag": "平淡切换",
        })
        self.generate_chime.assert_called_once()
        self.assertEqual(chat_store.get_recent_messages(), [])

        self.now += self.config["proactive"]["min_cooldown_sec"] / 2
        self.assertEqual(self.engine.evaluate_and_chime()["reason"], "cooldown")
        self.engine.on_heartbeat("chrome.exe", "Another video | YouTube")
        self.now += self.config["proactive"]["min_cooldown_sec"] / 2
        self.assertEqual(self.engine.evaluate_and_chime()["reason"], "dwell")
        self.engine.on_user_message()
        self.now += self.config["proactive"]["min_silence_after_chat_sec"]
        self.assertEqual(self.engine.evaluate_and_chime()["reason"], "model_skip")

    def test_deep_focus_uses_scene_dwell_and_deduplicates_model_skip(self):
        config = self.config["proactive"]
        config["triggers"]["deep_focus"] = True
        webui_store.save_config(self.config, sync_env=False)
        self.generate_chime.return_value = {"should_speak": False, "topic_tag": "", "message": ""}

        self.engine.on_heartbeat("Code.exe", "main.py")
        self.now += 2699
        self.engine.on_heartbeat("Code.exe", "other project")
        self.assertEqual(self.engine.evaluate_and_chime()["reason"], "dwell")
        self.now += 1
        self.assertEqual(self.engine.evaluate_and_chime()["trigger"], "deep_focus")
        self.now += config["min_cooldown_sec"]
        self.engine.on_heartbeat("Code.exe", "third project")
        self.assertEqual(self.engine.evaluate_and_chime()["reason"], "dwell")
        self.generate_chime.assert_called_once()

    def test_idle_impulse_requires_quiet_time_and_window_dwell(self):
        config = self.config["proactive"]
        config["triggers"]["idle_impulse"] = True
        config["min_cooldown_sec"] = 1000
        webui_store.save_config(self.config, sync_env=False)
        self.engine.on_heartbeat("chrome.exe", "First tab")
        self.now += 1999
        self.assertEqual(self.engine.evaluate_and_chime()["reason"], "dwell")
        self.engine.on_heartbeat("chrome.exe", "Second tab")
        self.now += 59
        self.assertEqual(self.engine.evaluate_and_chime()["reason"], "dwell")
        self.now += 1
        self.assertEqual(self.engine.evaluate_and_chime()["trigger"], "idle_impulse")

    def test_chime_persists_message_backoff_and_resets_on_user_message(self):
        config = self.config["proactive"]

        for unanswered in range(1, config["max_unanswered"] + 1):
            self.engine.on_user_returned(300)
            result = self.engine.evaluate_and_chime(force=False)
            self.assertTrue(result["ok"], result)
            messages = chat_store.get_recent_messages()
            self.assertEqual(len(messages), unanswered)
            message = messages[-1]
            self.assertEqual(message["id"], result["message_id"])
            self.assertEqual(message["role"], "assistant")
            self.assertEqual(message["source"], "proactive")
            self.assertEqual(message["content"], self.chime_result["message"])
            self.assertEqual(message["meta"]["trigger"], "returned_pc")
            self.assertEqual(message["meta"]["topic_tag"], self.chime_result["topic_tag"])
            self.assertEqual(message["meta"]["scene"], "general")
            self.assertEqual(self.engine.get_status()["consecutive_unanswered"], unanswered)
            self.now += config["min_cooldown_sec"]

        self.engine.on_user_returned(300)
        self.assertEqual(
            self.engine.evaluate_and_chime(force=False), {"ok": False, "reason": "unanswered_backoff"},
        )
        self.assertEqual(self.generate_chime.call_count, config["max_unanswered"])
        self.assertEqual(chat_store.get_recent_messages(), messages)

        self.engine.on_user_message()
        self.assertEqual(self.engine.get_status()["consecutive_unanswered"], 0)
        self.now += config["min_silence_after_chat_sec"]
        self.engine.on_user_returned(300)
        result = self.engine.evaluate_and_chime(force=False)
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.engine.get_status()["consecutive_unanswered"], 1)

    def test_default_backoff_starts_after_one_unanswered_chime(self):
        del self.config["proactive"]["max_unanswered"]
        webui_store.save_config(self.config, sync_env=False)
        config = webui_store.get_proactive_config()
        self.assertEqual(config["max_unanswered"], 1)

        self.engine.on_user_returned(300)
        self.assertTrue(self.engine.evaluate_and_chime()["ok"])
        self.engine.on_user_returned(300)
        expected = {"ok": False, "reason": "unanswered_backoff"}
        self.assertEqual(self.engine.evaluate_and_chime(), expected)
        self.now += config["min_cooldown_sec"]
        self.assertEqual(self.engine.evaluate_and_chime(), expected)
        self.generate_chime.assert_called_once()

        self.engine.on_user_message()
        self.now += config["min_silence_after_chat_sec"]
        self.engine.on_user_returned(300)
        self.assertTrue(self.engine.evaluate_and_chime()["ok"])
        self.assertEqual(self.generate_chime.call_count, 2)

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
        schedule_observation = self.enterContext(patch.object(main.screen_watcher, "maybe_schedule_observation"))
        evaluate = self.enterContext(patch.object(self.engine, "evaluate_and_chime"))
        summarize = self.enterContext(patch.object(llm, "summarize_activities"))
        generate_reply = self.enterContext(patch.object(
            llm, "generate_chat_reply_with_tools", return_value={"reply": "Hello!"},
        ))

        heartbeat = main.HeartbeatPayload(process_name="Code.exe", window_title="main.py")
        self.assertEqual(main.pc_heartbeat(heartbeat), {"ok": True})
        schedule_observation.assert_not_called()
        current = self.engine.get_status()["current"]
        self.assertEqual(current, {
            "process_name": "Code.exe", "window_title": "main.py", "scene": "coding",
            "started_at": self.now, "scene_started_at": self.now,
        })
        self.config["proactive"]["enabled"] = False
        webui_store.save_config(self.config, sync_env=False)
        self.assertEqual(main.pc_heartbeat(heartbeat), {"ok": True})
        schedule_observation.assert_called_once_with("Code.exe", "main.py")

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
