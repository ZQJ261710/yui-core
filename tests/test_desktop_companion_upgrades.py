import asyncio
import base64
import gc
import io
import tempfile
import unittest
import wave
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock, call, patch, sentinel

from brain import chat_store, db, llm, main, pc_agent, pc_tools, screen_watcher, token_tracker, tts
from brain import webui_api, webui_store
from voice_discord import bot


class TokenTrackerTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(token_tracker, "USAGE_DIR", Path(temp)))
        self.today = datetime(2026, 12, 2, 12)
        self.clock = self.enterContext(patch.object(token_tracker, "datetime"))
        self.clock.now.return_value = self.today

    def test_records_openai_and_deepseek_usage(self):
        openai_response = SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
            prompt_tokens_details=SimpleNamespace(cached_tokens=600),
        ))
        deepseek_response = SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=500,
            completion_tokens=100,
            prompt_cache_hit_tokens=300,
        ))
        token_tracker.record_usage("chat", "gpt-4o", openai_response)
        token_tracker.record_usage("screen_watch", "deepseek-chat", deepseek_response)

        stats = token_tracker.get_stats("day", now=self.today)
        openai_counts = {
            "requests": 1, "prompt_tokens": 1000, "completion_tokens": 200,
            "cached_tokens": 600, "total_tokens": 1200,
        }
        deepseek_counts = {
            "requests": 1, "prompt_tokens": 500, "completion_tokens": 100,
            "cached_tokens": 300, "total_tokens": 600,
        }
        self.assertEqual(stats["by_source"], {"chat": openai_counts, "screen_watch": deepseek_counts})
        self.assertEqual(stats["by_model"], {"gpt-4o": openai_counts, "deepseek-chat": deepseek_counts})
        self.assertEqual(stats["requests"], 2)
        self.assertEqual(stats["prompt_tokens"], 1500)
        self.assertEqual(stats["completion_tokens"], 300)
        self.assertEqual(stats["cached_tokens"], 900)
        self.assertEqual(stats["total_tokens"], 1800)

    def test_missing_usage_still_counts_each_request(self):
        response = SimpleNamespace()
        token_tracker.record_usage("chat", "gpt-4o", response)
        token_tracker.record_usage("chat", "gpt-4o", response)

        stats = token_tracker.get_stats("day", now=self.today)
        counts = {
            "requests": 2, "prompt_tokens": 0, "completion_tokens": 0,
            "cached_tokens": 0, "total_tokens": 0,
        }
        self.assertEqual({key: stats[key] for key in counts}, counts)
        self.assertEqual(stats["by_source"], {"chat": counts})
        self.assertEqual(stats["by_model"], {"gpt-4o": counts})
        self.assertEqual(stats["cache_hit_rate"], 0.0)

    def test_stats_scope_cost_conversion_and_monthly_budget(self):
        token_tracker.record_usage("chat", "gpt-4o", prompt_tokens=1000,
                                   completion_tokens=200, cached_tokens=600)
        self.clock.now.return_value = datetime(2026, 12, 1, 12)
        token_tracker.record_usage("chat", "gpt-4o", prompt_tokens=500,
                                   completion_tokens=100, cached_tokens=300)
        self.clock.now.return_value = datetime(2026, 11, 30, 12)
        token_tracker.record_usage("chat", "gpt-4o", prompt_tokens=200, completion_tokens=50)
        pricing = {
            "input_per_1m": 10.0, "output_per_1m": 20.0,
            "cached_input_per_1m": 2.0, "usd_to_cny": 7.0, "monthly_budget": 0.02,
        }
        self.clock.now.return_value = self.today

        for scope, requests, total, hit_rate, cost in (
            ("day", 1, 1200, 0.6, 0.0092),
            ("month", 2, 1800, 0.6, 0.0138),
            ("all", 3, 2050, 900 / 1700, 0.0168),
        ):
            for currency in ("USD", "CNY"):
                with self.subTest(scope=scope, currency=currency), patch.object(
                    webui_api, "get_llm_pricing", return_value={**pricing, "currency": currency},
                ):
                    stats = webui_api.api_token_stats(scope)
                    self.assertEqual(stats["scope"], scope)
                    self.assertEqual(stats["requests"], requests)
                    self.assertEqual(stats["total_tokens"], total)
                    self.assertEqual(stats["currency"], currency)
                    self.assertAlmostEqual(stats["cache_hit_rate"], hit_rate)
                    self.assertAlmostEqual(stats["estimated_cost"], cost)
                    cny, usd = (cost * 7, cost) if currency == "USD" else (cost, cost / 7)
                    self.assertAlmostEqual(stats["estimated_cost_cny"], cny)
                    self.assertAlmostEqual(stats["estimated_cost_usd"], usd)
                    self.assertAlmostEqual(stats["budget_percent"], 69.0)


class LLMUtilitiesTests(unittest.TestCase):
    def test_llm_timeout_clamps_to_supported_range(self):
        for configured, expected in ((5, 10.0), (999, 300.0), (42.5, 42.5)):
            with self.subTest(timeout=configured), patch.object(
                webui_store, "load_config", return_value={"llm": {"timeout_sec": configured}}
            ):
                self.assertEqual(webui_store.get_llm_timeout(), expected)

    def test_get_client_rebuilds_when_timeout_changes(self):
        base_url = "https://api.openai.com/v1"
        with (
            patch.object(llm, "_client", None),
            patch.object(llm, "_client_sig", None),
            patch.object(llm, "_get_llm_settings", return_value=("test-key", base_url, "gpt-4o")),
            patch.object(llm, "_get_llm_timeout", return_value=20.0) as timeout,
            patch.object(llm, "OpenAI", side_effect=[sentinel.first_client, sentinel.second_client]) as openai,
        ):
            self.assertIs(llm._get_client(), sentinel.first_client)
            self.assertIs(llm._get_client(), sentinel.first_client)
            timeout.return_value = 75.0
            self.assertIs(llm._get_client(), sentinel.second_client)
            self.assertIs(llm._get_client(), sentinel.second_client)

        self.assertEqual(openai.call_args_list, [
            call(api_key="test-key", base_url=base_url, timeout=20.0),
            call(api_key="test-key", base_url=base_url, timeout=75.0),
        ])

    def test_fetch_available_models_handles_openai_and_gemini(self):
        for base_url, endpoint, payload, model, headers, params in (
            (
                "https://api.openai.com/v1/", "https://api.openai.com/v1/models",
                {"data": [{"id": "gpt-4o"}]}, "gpt-4o",
                {"Authorization": "Bearer test-key"}, {},
            ),
            (
                "https://generativelanguage.googleapis.com", "https://generativelanguage.googleapis.com/v1beta/models",
                {"models": [{"name": "models/gemini-2.5-flash"}]}, "gemini-2.5-flash",
                {}, {"key": "test-key"},
            ),
        ):
            with self.subTest(base_url=base_url), patch.object(llm.httpx, "Client") as client:
                session = client.return_value.__enter__.return_value
                session.get.return_value.json.return_value = payload

                result = llm.fetch_available_models(base_url, "test-key")

                self.assertEqual(result, {"ok": True, "models": [model], "count": 1})
                session.get.assert_called_once_with(endpoint, headers=headers, params=params)

    def test_fetch_api_balance_handles_openrouter_and_deepseek(self):
        for base_url, endpoint, payload, provider, balance, detail in (
            (
                "https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1/credits",
                {"data": {"total_credits": 25.0, "total_usage": 7.5}},
                "openrouter", "17.50 USD", "7.50 of 25.00 USD used",
            ),
            (
                "https://api.deepseek.com/v1", "https://api.deepseek.com/user/balance",
                {"is_available": True, "balance_infos": [
                    {"total_balance": "12.34", "currency": "CNY"},
                    {"total_balance": "2.50", "currency": "USD"},
                ]},
                "deepseek", "12.34 CNY / 2.50 USD", "",
            ),
        ):
            with self.subTest(provider=provider), patch.object(llm.httpx, "Client") as client:
                session = client.return_value.__enter__.return_value
                session.get.return_value.json.return_value = payload

                result = llm.fetch_api_balance(base_url, "test-key", timeout_sec=8.0)

                self.assertEqual(result, {
                    "ok": True, "provider": provider, "balance_text": balance, "detail": detail,
                })
                client.assert_called_once_with(timeout=8.0, headers={"Authorization": "Bearer test-key"})
                session.get.assert_called_once_with(endpoint)

    def test_webui_tts_falls_back_to_edge_and_combines_audio_chunks(self):
        async def chunks():
            yield {"type": "audio", "data": b"first"}
            yield {"type": "WordBoundary", "text": "Hello"}
            yield {"type": "audio", "data": b"second"}

        for key in ("test-key", ""):
            config = {**webui_store.TTS_DEFAULTS, "gemini_api_key": key}
            with (
                self.subTest(has_key=bool(key)),
                patch.object(webui_api, "get_tts_config", return_value=config),
                patch.object(tts.httpx, "AsyncClient") as client,
                patch.object(webui_api.edge_tts, "Communicate") as edge,
                patch.object(webui_api.process_manager, "add_log"),
            ):
                post = AsyncMock(side_effect=tts.httpx.ConnectError("Gemini unavailable"))
                client.return_value.__aenter__.return_value.post = post
                edge.return_value.stream.return_value = chunks()
                result = asyncio.run(webui_api.synthesize_tts_bytes("Hello", provider="gemini"))

                self.assertEqual(result, (b"firstsecond", "audio/mpeg"))
                edge.assert_called_once_with(text="Hello", voice=config["voice"])
                if key:
                    post.assert_awaited_once()
                else:
                    client.assert_not_called()

    def test_webui_tts_returns_wav_from_gemini_pcm(self):
        pcm = b"\x01\x00\xff\xff\x02\x00"
        payload = {"candidates": [{"content": {"parts": [{"inlineData": {
            "mimeType": "audio/L16;rate=16000;channels=1",
            "data": base64.b64encode(pcm).decode("ascii"),
        }}]}}]}
        with (
            patch.object(webui_api, "get_tts_config", return_value=webui_store.TTS_DEFAULTS),
            patch.object(tts.httpx, "AsyncClient") as client,
            patch.object(webui_api.edge_tts, "Communicate") as edge,
        ):
            session = client.return_value.__aenter__.return_value
            session.post = AsyncMock(return_value=Mock(**{"json.return_value": payload}))
            wav_bytes, media_type = asyncio.run(webui_api.synthesize_tts_bytes(
                "Hello", provider="gemini", gemini_api_key="test-key",
            ))

        session.post.assert_awaited_once()
        edge.assert_not_called()
        self.assertEqual(media_type, "audio/wav")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            self.assertEqual(wav.getframerate(), 16000)
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)


class ScreenWatcherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(gc.collect)
        data = Path(temp.name)
        self.enterContext(patch.object(db, "DB_PATH", data / "yui.db"))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", data / "chat_history.db"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=data / "webui_config.json", ENV_PATH=data / ".env",
        ))
        self.enterContext(patch.object(pc_tools, "SCREENSHOT_DIR", data / "screenshots"))
        pc_tools.SCREENSHOT_DIR.mkdir()
        self.enterContext(patch.object(screen_watcher.process_manager, "add_log"))
        self.manager = screen_watcher.ScreenWatchManager()

    def configure_screen_watch(self, **overrides):
        watch = {"enabled": True, "cooldown_sec": 180, "use_vision": False, **overrides}
        webui_store.save_config({"probe": {"screen_watch": watch}}, sync_env=False)

    def test_vision_toggle_defaults_sync_and_screenshot_fallback(self):
        self.assertIs(webui_store.get_agent_config()["vision_enabled"], True)

        with patch.object(webui_api, "process_manager"):
            disabled = asyncio.run(webui_api.api_update_config(webui_api.ConfigUpdatePayload(
                probe={"screen_watch": {"use_vision": False}},
            )))
            self.assertIs(disabled["config"]["agent"]["vision_enabled"], False)
            self.assertIs(webui_store.get_agent_config()["vision_enabled"], False)

            enabled = asyncio.run(webui_api.api_update_config(webui_api.ConfigUpdatePayload(
                agent={"vision_enabled": True},
            )))
            self.assertIs(enabled["config"]["probe"]["screen_watch"]["use_vision"], True)
            self.assertIs(webui_store.get_screen_watch_config()["use_vision"], True)

        self.configure_screen_watch(enabled=True, use_vision=True)
        cfg = {"vision_enabled": False}
        spec = pc_tools.get_tool_spec("pc_screenshot")
        self.assertIsNotNone(spec)
        png = pc_tools.encode_rgb_png([b"\x00\x00\x00"], width=1, height=1)

        def capture(path, *, max_width):
            path.write_bytes(png)
            return {
                "path": str(path),
                "url": f"/api/agent/screenshots/{path.name}",
                "filename": path.name,
            }

        with (
            patch.object(pc_tools, "_capture_screen_png", side_effect=capture),
            patch.object(llm, "has_api_key", return_value=True),
            patch.object(
                llm, "analyze_image_with_vision", side_effect=["A desktop window", RuntimeError("no vision")],
            ) as analyze,
        ):
            result, [attachment] = pc_agent._run_tool_now(spec, {}, cfg)
            analyze.assert_called_once_with(attachment["path"], ANY)
            self.assertEqual(result["vision_analysis"], "A desktop window")

            analyze.reset_mock()
            result, [attachment] = pc_agent._run_tool_now(spec, {}, cfg)
            analyze.assert_called_once_with(attachment["path"], ANY)
            self.assertIn("no vision", result["vision_note"])
            self.assertNotIn("vision_analysis", result)
            self.assertEqual(Path(attachment["path"]).read_bytes(), png)

    def test_classifies_foreground_processes(self):
        for process, expected in (
            ("Code.exe", "coding"), ("VALORANT-Win64-Shipping.exe", "gaming"),
            ("vlc.exe", "video"), ("Discord.exe", "chat"),
            ("chrome.exe", "browsing"), ("notepad.exe", "general"),
        ):
            with self.subTest(process=process):
                self.assertEqual(screen_watcher.classify_scene(process, "Untitled"), expected)

    def test_self_immunity_covers_console_ignored_process_and_private_window(self):
        self.configure_screen_watch()
        for process, title, expected in (
            ("chrome.exe", "Yui Core - Console", True),
            ("Taskmgr.exe", "Task Manager", True),
            ("msedge.exe", "New tab - InPrivate", True),
            ("firefox.exe", "Sign in - 1Password", True),
            ("chrome.exe", "New Incognito Tab", True),
            ("Code.exe", "main.py - yui", False),
        ):
            with self.subTest(process=process, title=title):
                self.assertIs(screen_watcher.is_self_immune(process, title), expected)

    def test_global_and_per_scene_cooldowns(self):
        self.configure_screen_watch(cooldown_sec=40)
        clock = Mock(return_value=100.0)
        coding = ("Code.exe", "main.py - yui")
        browsing = ("chrome.exe", "New tab")
        with (
            patch.object(screen_watcher, "time", SimpleNamespace(monotonic=clock)),
            patch.object(llm, "has_api_key", return_value=True),
            patch.object(llm, "generate_screen_reaction", return_value="I see your window.") as reaction,
            patch.object(screen_watcher.threading, "Thread") as thread,
        ):
            self.assertTrue(self.manager.observe_now(*coding)["ok"])
            clock.return_value = 110.0
            self.assertFalse(self.manager.maybe_schedule_observation(*browsing))
            self.assertEqual(self.manager.observe_now(*coding)["reason"], "cooldown")
            self.assertEqual(self.manager.observe_now(*browsing)["reason"], "cooldown")
            reaction.assert_called_once()

            clock.return_value = 131.0
            self.assertFalse(self.manager.maybe_schedule_observation(*coding))
            thread.assert_not_called()
            self.assertEqual(self.manager.observe_now(*coding)["reason"], "cooldown")
            blocked = self.manager.observe_now(*browsing)
            self.assertIs(blocked["ok"], False)
            self.assertEqual(blocked["reason"], "cooldown")
            reaction.assert_called_once()

            clock.return_value = 140.0
            status = self.manager.get_status()
            self.assertEqual(status["global_cooldown_remaining_sec"], 0)
            self.assertEqual(status["scene_cooldowns"]["coding"], 0)
            self.assertTrue(self.manager.observe_now(*browsing)["ok"])

            clock.return_value = 180.0
            self.assertTrue(self.manager.observe_now(*coding)["ok"])
            self.assertEqual(reaction.call_count, 3)

    def test_sleep_mode_blocks_greeting_and_screen_observation_scheduling(self):
        self.configure_screen_watch()
        response = asyncio.run(webui_api.api_probe_sleep(webui_api.ProbeSleepPayload(sleep=True)))
        self.assertEqual(response, {"ok": True, "sleep_mode": True})
        config = asyncio.run(webui_api.api_get_config())["probe"]["screen_watch"]
        self.assertTrue(config["enabled"])
        self.assertTrue(config["sleep_mode"])
        with patch.object(db, "get_user_state") as get_state:
            response = main.voice_greet(main.GreetPayload(force=False))
        self.assertEqual(response, {"should_speak": False, "reason": "sleep_mode", "text": ""})
        get_state.assert_not_called()

        process, title = "Code.exe", "main.py - yui"
        timestamp = "2026-12-02T11:59:00Z"
        db.init_db()
        with (
            patch.object(screen_watcher.threading, "Thread") as thread,
            patch.object(main, "screen_watcher", self.manager),
            patch.object(main, "get_proactive_config", return_value={"enabled": False}),
        ):
            self.assertFalse(self.manager.maybe_schedule_observation(process, title))
            with patch.object(
                self.manager, "maybe_schedule_observation", wraps=self.manager.maybe_schedule_observation,
            ) as schedule:
                response = main.pc_heartbeat(main.HeartbeatPayload(
                    process_name=process, window_title=title, timestamp=timestamp,
                ))
            schedule.assert_called_once_with(process, title)
        self.assertEqual(response, {"ok": True})
        self.assertEqual(db.get_user_state()["last_active_at"], timestamp)
        thread.assert_not_called()

    def test_voice_greet_obeys_cooldown(self):
        self.configure_screen_watch(sleep_mode=False)
        db.init_db()
        db.update_last_greeted("2026-12-02T11:59:00Z")
        now = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
        with (
            patch.object(db, "now_utc", return_value=now),
            patch.object(main, "get_cooldown_minutes", return_value=10),
            patch.object(llm, "generate_greeting") as generate,
        ):
            response = main.voice_greet(main.GreetPayload(force=False))
        self.assertEqual(response, {"should_speak": False, "reason": "cooldown", "text": ""})
        generate.assert_not_called()

    def test_observe_now_persists_assistant_message_and_screenshot(self):
        self.configure_screen_watch(enabled=False, use_vision=True)
        process, title = "Code.exe", "main.py - yui"
        text = "Looks like you're working on main.py."
        png = pc_tools.encode_rgb_png([b"\x00\x00\x00"], width=1, height=1)

        def capture(path, *, max_width):
            path.write_bytes(png)

        with (
            patch.object(screen_watcher, "get_foreground_window", return_value=(process, title)),
            patch.object(pc_tools, "_capture_screen_png", side_effect=capture) as screenshot,
            patch.object(llm, "has_api_key", return_value=True),
            patch.object(llm, "generate_screen_reaction", return_value=text) as reaction,
        ):
            result = self.manager.observe_now(process, title, force=True)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["scene"], "coding")
        [message] = chat_store.get_recent_messages()
        self.assertEqual(message["id"], result["message_id"])
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(message["source"], "screen_watch")
        self.assertEqual(message["content"], text)
        [attachment] = message["meta"]["attachments"]
        image_path = Path(attachment["path"])
        self.assertEqual(message["meta"], {
            "process_name": process, "window_title": title, "scene": "coding",
            "attachments": [{
                "type": "image", "path": str(image_path), "filename": image_path.name,
                "url": f"/api/agent/screenshots/{image_path.name}",
            }],
        })
        self.assertEqual(image_path.parent, pc_tools.SCREENSHOT_DIR)
        self.assertEqual(image_path.read_bytes(), png)
        screenshot.assert_called_once_with(image_path, max_width=1024)
        reaction.assert_called_once_with(process, title, "coding", image_path=image_path, history=[])


class DiscordVoiceQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_speak_in_channel_plays_queued_messages_sequentially(self):
        queue = asyncio.Queue(maxsize=8)
        self.enterContext(patch.object(bot, "_tts_queue", queue))
        self.enterContext(patch.object(bot, "_tts_worker_task", None))
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        playback = []

        async def play_line(channel, text):
            playback.append(("start", text))
            if text == "First message":
                first_started.set()
                await release_first.wait()
            playback.append(("finish", text))

        with patch.object(bot, "_play_tts_line", side_effect=play_line) as play:
            await bot.speak_in_channel(sentinel.channel, "First message")
            worker = bot._tts_worker_task
            self.assertIsNotNone(worker)
            try:
                await asyncio.wait_for(first_started.wait(), timeout=1.0)
                await bot.speak_in_channel(sentinel.channel, "Second message")
                await asyncio.sleep(0)
                self.assertIs(bot._tts_worker_task, worker)
                self.assertEqual(playback, [("start", "First message")])
            finally:
                release_first.set()
                await asyncio.wait_for(worker, timeout=1.0)

        await asyncio.wait_for(queue.join(), timeout=1.0)
        self.assertTrue(queue.empty())
        self.assertEqual(play.await_args_list, [
            call(sentinel.channel, "First message"), call(sentinel.channel, "Second message"),
        ])
        self.assertEqual(playback, [
            ("start", "First message"), ("finish", "First message"),
            ("start", "Second message"), ("finish", "Second message"),
        ])

    async def test_playback_watchdog_stops_voice_client_without_after_callback(self):
        vc = Mock(spec=["stop"])
        with patch.object(bot, "play_smooth", return_value=None) as play:
            result = await asyncio.wait_for(
                bot._play_with_watchdog(vc, sentinel.source, max_seconds=0.08), timeout=2.0,
            )

        self.assertIsNone(result)
        play.assert_awaited_once_with(vc, sentinel.source, after=ANY)
        vc.stop.assert_called_once_with()

    async def test_discord_tts_writes_edge_mp3_after_gemini_failure(self):
        audio = b"mock MP3 audio"

        async def save(path):
            Path(path).write_bytes(audio)

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(bot, "TTS_PROVIDER", "gemini"),
            patch.object(bot, "TTS_VOICE", "en-US-JennyNeural"),
            patch.object(bot, "TTS_GEMINI_API_KEY", "test-key"),
            patch.object(bot, "synthesize_gemini_audio", side_effect=RuntimeError("Gemini failed")) as gemini,
            patch.object(bot.edge_tts, "Communicate") as edge,
        ):
            edge.return_value.save = AsyncMock(side_effect=save)
            out_base = Path(temp) / "line"
            path = await bot.synthesize_tts_to_file("Hello", out_base)

            self.assertEqual(path, out_base.with_suffix(".mp3"))
            self.assertEqual(path.read_bytes(), audio)
            gemini.assert_awaited_once_with("Hello", bot.TTS_GEMINI_VOICE, bot.TTS_GEMINI_MODEL, "test-key")
            edge.assert_called_once_with(text="Hello", voice="en-US-JennyNeural")
            edge.return_value.save.assert_awaited_once_with(str(path))

    async def test_discord_tts_writes_wav_when_gemini_succeeds(self):
        wav = tts._pcm_to_wav(b"\x01\x00\xff\xff", "rate=24000;channels=1")
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(bot, "TTS_PROVIDER", "gemini"),
            patch.object(bot, "TTS_GEMINI_API_KEY", "test-key"),
            patch.object(bot, "synthesize_gemini_audio", return_value=(wav, "audio/wav")) as gemini,
            patch.object(bot.edge_tts, "Communicate") as edge,
        ):
            out_base = Path(temp) / "line"
            path = await bot.synthesize_tts_to_file("Hello", out_base)

            self.assertEqual(path, out_base.with_suffix(".wav"))
            self.assertEqual(path.read_bytes(), wav)
            gemini.assert_awaited_once_with("Hello", bot.TTS_GEMINI_VOICE, bot.TTS_GEMINI_MODEL, "test-key")
            edge.assert_not_called()
