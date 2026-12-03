import asyncio
import gc
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from brain import chat_store, db, llm, main, qwen_tts, voice_policy, webui_api, webui_store
from voice_discord import bot


async def edge_chunks():
    yield {"type": "audio", "data": b"edge"}
    yield {"type": "WordBoundary"}
    yield {"type": "audio", "data": b"-audio"}


class SmartVoiceApiTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(gc.collect)
        self.enterContext(patch.dict(os.environ, {}, clear=False))
        self.enterContext(patch.object(db, "DB_PATH", folder / "yui.db"))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", folder / "chat.db"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=folder / "config.json", ENV_PATH=folder / ".env",
        ))
        self.enterContext(patch.object(main.process_manager, "add_log"))
        # Skip the app lifespan so the background schedulers stay idle.
        self.client = TestClient(main.app)
        self.addCleanup(self.client.close)

    def test_config_persists_normalized_qwen_and_smart_voice_settings(self):
        response = self.client.put("/api/config", json={
            "tts": {"provider": "qwen", "qwen_api_key": " test-key ", "qwen_model": " test-model ",
                    "qwen_voice": " test-voice ", "qwen_speech_rate": "3.4"},
            "smart_voice": {"enabled": "off", "dual_output": "yes", "random_probability": "1.5",
                            "emotion_probability": "-0.1", "min_chars": "12", "max_chars": 3,
                            "cooldown_seconds": -4},
        })
        self.assertEqual(response.status_code, 200, response.text)
        tts = webui_store.get_tts_config()
        expected_tts = {"provider": "qwen", "qwen_api_key": "test-key", "qwen_model": "test-model",
                        "qwen_voice": "test-voice", "qwen_speech_rate": 2.0}
        self.assertEqual({key: tts[key] for key in expected_tts}, expected_tts)
        smart = webui_store.get_smart_voice_config()
        self.assertEqual(smart, {**voice_policy.SMART_VOICE_DEFAULTS, "enabled": False,
                                 "dual_output": True, "random_probability": 1.0, "emotion_probability": 0.0,
                                 "min_chars": 12, "max_chars": 12, "cooldown_seconds": 0})
        env = webui_store.build_tts_env(webui_store.load_config())
        expected_env = {f"TTS_{key.upper()}": str(value) for key, value in expected_tts.items()}
        expected_env.update(SMART_VOICE_ENABLED="0", SMART_VOICE_DUAL_OUTPUT="1")
        self.assertEqual({key: env[key] for key in expected_env}, expected_env)

    def test_qwen_rate_lower_bound_and_invalid_default(self):
        for rate, expected in (("0.1", 0.5), ("invalid", webui_store.TTS_DEFAULTS["qwen_speech_rate"])):
            with self.subTest(rate=rate):
                webui_store.save_config({"tts": {"qwen_speech_rate": rate}}, sync_env=False)
                self.assertEqual(webui_store.get_tts_config()["qwen_speech_rate"], expected)

    def test_qwen_stream_and_preview_return_audio(self):
        payload = {"text": "Hello there", "provider": "qwen", "qwen_api_key": " request-key ",
                   "qwen_model": "request-model", "qwen_voice": "request-voice", "qwen_speech_rate": 1.35}
        for route in ("stream", "preview"):
            with (
                self.subTest(route=route),
                patch.object(qwen_tts, "synthesize_qwen_tts", return_value=(b"qwen-audio", "audio/wav")) as synth,
                patch.object(webui_api.edge_tts, "Communicate") as edge,
            ):
                response = self.client.post(f"/api/tts/{route}", json=payload)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual((response.content, response.headers["content-type"]), (b"qwen-audio", "audio/wav"))
                synth.assert_awaited_once_with(
                    "Hello there", api_key="request-key", model="request-model", voice="request-voice", speech_rate=1.35,
                )
                edge.assert_not_called()

    def test_qwen_stream_falls_back_while_preview_returns_error(self):
        payload = {"text": "Try Edge", "provider": "qwen", "voice": "zh-CN-YunxiNeural"}
        with (
            patch.object(qwen_tts, "synthesize_qwen_tts", side_effect=RuntimeError("Qwen unavailable")) as synth,
            patch.object(webui_api.edge_tts, "Communicate") as edge,
        ):
            edge.return_value.stream.side_effect = edge_chunks
            stream = self.client.post("/api/tts/stream", json=payload)
            self.assertEqual(stream.status_code, 200, stream.text)
            self.assertEqual((stream.content, stream.headers["content-type"]), (b"edge-audio", "audio/mpeg"))
            synth.assert_awaited_once()
            edge.assert_called_once_with(text="Try Edge", voice="zh-CN-YunxiNeural")
            edge.reset_mock()

            preview = self.client.post("/api/tts/preview", json=payload)
            self.assertEqual(preview.status_code, 500, preview.text)
            self.assertIn("Qwen unavailable", preview.json()["detail"])
            self.assertEqual(synth.await_count, 2)
            edge.assert_not_called()

    def test_chat_attaches_voice_decision_to_response_and_saved_reply(self):
        db.init_db()
        webui_store.save_config({
            **{section: {"enabled": False} for section in ("life", "memory", "weather", "agent")},
            "companion_fx": {"stickers_enabled": False},
            "smart_voice": {"enabled": True, "dual_output": False},
        }, sync_env=False)
        cases = (
            ({"message": "Hello", "input_is_voice": True}, "I heard you.", "voice_mirror", True),
            ({"message": "用语音回复"}, "Speaking now.", "explicit_request", True),
            ({"message": "Where is it?"}, "See https://example.test/", "unsuitable_content", False),
        )
        with patch.object(main.proactive_engine, "on_user_message"), patch.object(main, "publish_saved_chat"):
            for payload, reply, reason, speak in cases:
                with (
                    self.subTest(reason=reason),
                    patch.object(llm, "generate_chat_reply_with_tools", return_value={"reply": reply}),
                ):
                    response = self.client.post("/chat", json=payload)
                    self.assertEqual(response.status_code, 200, response.text)
                    data = response.json()
                    self.assertEqual(data["voice"], {"should_speak": speak, "reason": reason,
                                                    "spoken_text": reply, "dual_output": False})
                    publish_calls = main.publish_saved_chat.call_args_list
                    self.assertEqual(publish_calls[-1].args[0]["voice"], data["voice"])

    def test_voice_chat_forwards_transcript_as_voice_input(self):
        transcript = {"text": "Spoken question", "provider": "test-stt", "model": "test-model"}
        with (
            patch.object(webui_api.stt, "transcribe_audio", return_value=transcript) as transcribe,
            patch.object(main, "chat_endpoint", return_value={"reply": "Spoken answer"}) as chat,
        ):
            response = self.client.post("/api/voice/chat", files={"file": ("voice.wav", b"audio", "audio/wav")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["transcript"], transcript["text"])
        self.assertEqual(response.json()["reply"], "Spoken answer")
        transcribe.assert_awaited_once_with(b"audio", mime_type="audio/wav", filename="voice.wav", language=None)
        chat.assert_called_once_with(main.ChatPayload(message=transcript["text"], source="voice_web", input_is_voice=True))


class DiscordSmartVoiceTests(unittest.TestCase):
    def test_qwen_audio_file_and_edge_fallback(self):
        async def save_edge(path):
            Path(path).write_bytes(b"edge-audio")

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.multiple(bot, TTS_PROVIDER="qwen", TTS_QWEN_API_KEY="test-key", TTS_QWEN_MODEL="test-model",
                           TTS_QWEN_VOICE="test-voice", TTS_QWEN_SPEECH_RATE=1.25, TTS_VOICE="zh-CN-YunxiNeural"),
            patch.object(qwen_tts, "synthesize_qwen_tts", return_value=(b"qwen-audio", "audio/wav")) as synth,
            patch.object(bot.edge_tts, "Communicate") as edge,
        ):
            base = Path(folder) / "reply"
            wav = asyncio.run(bot.synthesize_tts_to_file("Hello", base))
            self.assertEqual((wav, wav.read_bytes()), (base.with_suffix(".wav"), b"qwen-audio"))
            synth.assert_awaited_once_with(
                "Hello", api_key="test-key", model="test-model", voice="test-voice", speech_rate=1.25,
            )
            edge.assert_not_called()

            synth.side_effect = RuntimeError("Qwen unavailable")
            edge.return_value.save = AsyncMock(side_effect=save_edge)
            mp3 = asyncio.run(bot.synthesize_tts_to_file("Hello", base))
            self.assertEqual((mp3, mp3.read_bytes()), (base.with_suffix(".mp3"), b"edge-audio"))
            self.assertEqual(synth.await_count, 2)
            edge.assert_called_once_with(text="Hello", voice="zh-CN-YunxiNeural")
            edge.return_value.save.assert_awaited_once_with(str(mp3))

    def test_voice_attachment_and_smart_reply_decision(self):
        attachment = SimpleNamespace(filename="voice.OGG", content_type=None)
        self.assertTrue(bot.is_voice_message(SimpleNamespace(attachments=[attachment])))
        self.assertFalse(bot.is_voice_message(SimpleNamespace(attachments=[])))
        self.assertEqual(bot.get_smart_voice_reply({}), ("", True))
        voice = {"should_speak": True, "spoken_text": " Hello ", "dual_output": False}
        self.assertEqual(bot.get_smart_voice_reply({"voice": voice}), ("Hello", False))
        self.assertEqual(bot.get_smart_voice_reply({"voice": {**voice, "should_speak": False}}), ("", False))

    def test_on_message_does_not_upload_audio_file_and_speaks_in_voice_channel(self):
        from unittest.mock import MagicMock

        channel = SimpleNamespace(id=56, name="chat", typing=MagicMock(), send=AsyncMock())
        typing_ctx = channel.typing.return_value
        typing_ctx.__aenter__ = AsyncMock(return_value=None)
        typing_ctx.__aexit__ = AsyncMock(return_value=False)
        message = SimpleNamespace(
            author=SimpleNamespace(bot=False, id=34),
            content="早呀",
            channel=channel,
            mentions=(),
            reference=None,
            attachments=[],
        )
        voice_ch = SimpleNamespace(name="私密语音")
        fake_bot_user = SimpleNamespace(id=12)

        with (
            patch.multiple(bot, TARGET_USER_ID=34, CHAT_CHANNEL_IDS={56}),
            patch.object(bot, "_bot_user", fake_bot_user, create=True),
            patch.object(bot.commands.Bot, "user", new_callable=lambda: property(lambda _self: fake_bot_user)),
            patch.object(bot, "fetch_chat_reply", AsyncMock(return_value={
                "reply": "早安呀，快十点半了。",
                "voice": {"should_speak": True, "spoken_text": "早安呀，快十点半了。", "dual_output": True},
            })),
            patch.object(bot, "synthesize_tts_to_file", AsyncMock()) as synth_file,
            patch.object(bot, "find_user_voice_channel", return_value=voice_ch),
            patch.object(bot, "speak_in_channel", AsyncMock()) as speak_ch,
        ):
            asyncio.run(bot.on_message(message))

        channel.send.assert_awaited_once_with("早安呀，快十点半了。")
        synth_file.assert_not_called()
        speak_ch.assert_awaited_once_with(voice_ch, "早安呀，快十点半了。")
