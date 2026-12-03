import base64
import io
import struct
import tempfile
import unittest
import wave
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import main, stt, webui_api, webui_store
from probe_pc import voice_ptt


class SpeechToTextTests(unittest.IsolatedAsyncioTestCase):
    async def test_transcribe_audio_selects_provider(self):
        audio = b"test audio"
        for voice, tts, expected in (
            ({"stt_provider": "auto", "gemini_api_key": "test-key"}, {}, "gemini"),
            ({"stt_provider": "auto"}, {"gemini_api_key": "test-key"}, "gemini"),
            ({"stt_provider": "auto"}, {}, "openai"),
            ({"stt_provider": "openai", "gemini_api_key": "test-key"}, {}, "openai"),
            ({"stt_provider": "gemini"}, {}, "gemini"),
        ):
            with (
                self.subTest(voice=voice, tts=tts),
                patch.object(stt, "transcribe_with_gemini", return_value="Gemini text") as gemini,
                patch.object(stt, "transcribe_with_openai", return_value="OpenAI text") as openai,
            ):
                result = await stt.transcribe_audio(audio, cfg={"voice": voice, "tts": tts})

                self.assertEqual(result["provider"], expected)
                if expected == "gemini":
                    self.assertEqual(result["text"], "Gemini text")
                    gemini.assert_awaited_once()
                    openai.assert_not_called()
                else:
                    self.assertEqual(result["text"], "OpenAI text")
                    openai.assert_awaited_once()
                    gemini.assert_not_called()

    async def test_transcribe_with_gemini_uploads_inline_audio_and_filters_silence(self):
        audio = b"test audio"
        for text, expected in ((" Hello ", "Hello"), ("[silence]", "")):
            response = Mock()
            response.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": text}]}}],
            }
            with self.subTest(text=text), patch.object(stt.httpx, "AsyncClient") as client:
                session = client.return_value.__aenter__.return_value
                session.post = AsyncMock(return_value=response)

                result = await stt.transcribe_with_gemini(
                    audio, "audio/wav; rate=16000", "models/gemini-2.5-flash", "test-key",
                )

                self.assertEqual(result, expected)
                session.post.assert_awaited_once()
                args, kwargs = session.post.await_args
                self.assertEqual(args, (
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                ))
                self.assertEqual(kwargs["headers"], {"x-goog-api-key": "test-key"})
                [content] = kwargs["json"]["contents"]
                prompt, inline_audio = content["parts"]
                self.assertIn("Transcribe", prompt["text"])
                self.assertEqual(inline_audio, {"inlineData": {
                    "mimeType": "audio/wav",
                    "data": base64.b64encode(audio).decode("ascii"),
                }})
                response.raise_for_status.assert_called_once_with()

    async def test_transcribe_with_openai_uploads_multipart_audio_and_extracts_text(self):
        audio = b"test audio"
        response = Mock()
        response.json.return_value = {"text": " Hello "}
        with patch.object(stt.httpx, "AsyncClient") as client:
            session = client.return_value.__aenter__.return_value
            session.post = AsyncMock(return_value=response)

            result = await stt.transcribe_with_openai(
                audio, "audio/wav; rate=16000", "clip.wav",
                "https://example.test/v1/", "test-key", "whisper-1", "en",
            )

        self.assertEqual(result, "Hello")
        session.post.assert_awaited_once_with(
            "https://example.test/v1/audio/transcriptions",
            headers={"Authorization": "Bearer test-key"},
            files={"file": ("clip.wav", audio, "audio/wav")},
            data={"model": "whisper-1", "language": "en"},
        )
        response.raise_for_status.assert_called_once_with()

    async def test_transcribe_audio_rejects_empty_audio(self):
        with self.assertRaisesRegex(ValueError, "Audio is empty"):
            await stt.transcribe_audio(b"", cfg={})

    async def test_transcribe_audio_rejects_oversized_audio(self):
        with self.assertRaisesRegex(ValueError, "Audio exceeds"):
            await stt.transcribe_audio(b"\x00" * (stt.MAX_AUDIO_BYTES + 1), cfg={})


class VoiceConfigTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(webui_store, "CONFIG_PATH", Path(temp) / "webui_config.json"))

    def test_voice_defaults(self):
        self.assertEqual(webui_store.load_config()["voice"], {
            "stt_provider": "auto",
            "stt_base_url": "",
            "stt_api_key": "",
            "stt_model": "whisper-1",
            "stt_language": "zh",
            "gemini_api_key": "",
            "gemini_model": "gemini-2.5-flash",
            "ptt_enabled": False,
            "ptt_auto_start": False,
            "ptt_hotkey": "right_alt",
            "ptt_play_reply": True,
            "ptt_sample_rate": 16000,
        })

    def test_voice_config_round_trip_normalizes_values_and_builds_env(self):
        saved = webui_store.save_config({"voice": {
            "stt_provider": " Gemini ",
            "stt_base_url": "https://example.test/v1",
            "stt_api_key": "test-openai-key",
            "stt_model": "test-whisper",
            "stt_language": "en",
            "gemini_api_key": "test-gemini-key",
            "gemini_model": "test-gemini",
            "ptt_enabled": "yes",
            "ptt_auto_start": "on",
            "ptt_hotkey": " f9 ",
            "ptt_play_reply": "false",
            "ptt_sample_rate": "96000",
        }}, sync_env=False)
        loaded = webui_store.load_config()
        voice = loaded["voice"]

        self.assertEqual(voice, saved["voice"])
        self.assertEqual(voice, {
            "stt_provider": "gemini",
            "stt_base_url": "https://example.test/v1",
            "stt_api_key": "test-openai-key",
            "stt_model": "test-whisper",
            "stt_language": "en",
            "gemini_api_key": "test-gemini-key",
            "gemini_model": "test-gemini",
            "ptt_enabled": True,
            "ptt_auto_start": True,
            "ptt_hotkey": "f9",
            "ptt_play_reply": False,
            "ptt_sample_rate": 48000,
        })
        self.assertIs(voice["ptt_enabled"], True)
        self.assertIs(voice["ptt_auto_start"], True)
        self.assertIs(voice["ptt_play_reply"], False)
        self.assertEqual(webui_store.build_voice_env(loaded), {
            "VOICE_PTT_HOTKEY": "f9",
            "VOICE_PTT_PLAY_REPLY": "0",
            "VOICE_PTT_SAMPLE_RATE": "48000",
        })

    def test_voice_config_falls_back_to_auto_and_clamps_low_sample_rate(self):
        webui_store.save_config({"voice": {
            "stt_provider": "unsupported",
            "ptt_sample_rate": 4000,
        }}, sync_env=False)
        loaded = webui_store.load_config()

        self.assertEqual(loaded["voice"]["stt_provider"], "auto")
        self.assertEqual(loaded["voice"]["ptt_sample_rate"], 8000)
        self.assertEqual(webui_store.build_voice_env(loaded), {
            "VOICE_PTT_HOTKEY": "right_alt",
            "VOICE_PTT_PLAY_REPLY": "1",
            "VOICE_PTT_SAMPLE_RATE": "8000",
        })


class VoiceApiTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(webui_api.router)
        self.client = self.enterContext(TestClient(app))
        self.audio = b"test audio"
        self.files = {"file": ("clip.wav", self.audio, "audio/wav")}

    def test_split_tts_sentences_merges_short_chunks_within_limit(self):
        long_sentence = "这是一句长度足够的台词。"
        second_sentence = "接下来是另一句独立台词！"
        text = f"好。{long_sentence}嗯？{second_sentence}"

        self.assertEqual(
            webui_api.split_tts_sentences(text, min_chunk=8, max_chunk=len(long_sentence) + 2),
            [f"好。{long_sentence}", f"嗯？{second_sentence}"],
        )

    def test_tts_stream_returns_audio_and_refreshes_lru_cache(self):
        webui_api.clear_tts_cache()
        self.addCleanup(webui_api.clear_tts_cache)
        calls = []

        async def stream_edge_audio(text, voice):
            calls.append((text, voice))
            yield b"audio:"
            yield text.encode("ascii")

        with (
            patch.object(webui_api, "get_tts_config", return_value={"provider": "edge", "voice": "test-voice"}),
            patch.object(webui_api, "_TTS_CACHE_MAX", 2),
            patch.object(webui_api, "_stream_edge_audio", stream_edge_audio),
        ):
            for sentence, cached in (
                ("First!", False),
                ("Second!", False),
                ("First!", True),
                ("Third!", False),
                ("First!", True),
                ("Second!", False),
            ):
                with self.subTest(sentence=sentence, cached=cached):
                    with self.client.stream("POST", "/api/tts/stream", json={"text": sentence}) as response:
                        body = b"".join(response.iter_bytes())
                        self.assertEqual(response.status_code, 200, body)
                        self.assertEqual(response.headers["content-type"], "audio/mpeg")
                        self.assertEqual(body, b"audio:" + sentence.encode("ascii"))
                        self.assertEqual("content-length" in response.headers, cached)

        self.assertEqual(calls, [
            ("First!", "test-voice"), ("Second!", "test-voice"),
            ("Third!", "test-voice"), ("Second!", "test-voice"),
        ])

    def test_voice_transcribe_returns_text_and_metadata(self):
        result = {"text": "Hello", "provider": "openai", "model": "whisper-1"}
        with patch.object(stt, "transcribe_audio", return_value=result) as transcribe:
            response = self.client.post(
                "/api/voice/transcribe", files=self.files, data={"language": "en"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"ok": True, **result})
        transcribe.assert_awaited_once_with(
            self.audio, mime_type="audio/wav", filename="clip.wav", language="en",
        )

    def test_voice_transcribe_rejects_empty_file(self):
        with patch.object(stt, "transcribe_audio") as transcribe:
            response = self.client.post(
                "/api/voice/transcribe", files={"file": ("empty.wav", b"", "audio/wav")},
            )

        self.assertEqual(response.status_code, 400, response.text)
        transcribe.assert_not_called()

    def test_voice_chat_skips_chat_and_tts_when_transcript_is_empty(self):
        result = {"text": "", "provider": "openai", "model": "whisper-1"}
        with (
            patch.object(stt, "transcribe_audio", return_value=result) as transcribe,
            patch.object(main, "chat_endpoint") as chat,
            patch.object(webui_api, "synthesize_tts_bytes") as synthesize,
        ):
            response = self.client.post(
                "/api/voice/chat", files=self.files, data={"include_tts": "true"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {
            "ok": True, "empty": True, "transcript": "", "reply": "",
            "provider": "openai", "model": "whisper-1",
        })
        self.assertIs(response.json()["empty"], True)
        transcribe.assert_awaited_once_with(
            self.audio, mime_type="audio/wav", filename="clip.wav", language=None,
        )
        chat.assert_not_called()
        synthesize.assert_not_called()

    def test_voice_chat_returns_original_reply_and_synthesizes_only_dialogue(self):
        result = {"text": "Hello", "provider": "openai", "model": "whisper-1"}
        dialogue = "你好，很高兴见到你。"
        reply = f"*（笑）* {dialogue}"
        audio = b"test reply audio"
        with (
            patch.object(stt, "transcribe_audio", return_value=result) as transcribe,
            patch.object(main, "chat_endpoint", return_value={"reply": reply}) as chat,
            patch.object(webui_api, "synthesize_tts_bytes", return_value=(audio, "audio/wav")) as synthesize,
        ):
            response = self.client.post(
                "/api/voice/chat", files=self.files,
                data={"source": "ptt", "language": "en", "include_tts": "true"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {
            "ok": True, "empty": False, "transcript": "Hello", "reply": reply,
            "provider": "openai", "model": "whisper-1",
            "audio_b64": base64.b64encode(audio).decode("ascii"),
            "audio_mime": "audio/wav",
        })
        transcribe.assert_awaited_once_with(
            self.audio, mime_type="audio/wav", filename="clip.wav", language="en",
        )
        chat.assert_called_once_with(main.ChatPayload(message="Hello", source="ptt"))
        synthesize.assert_awaited_once_with(dialogue)


class VoicePttTests(unittest.TestCase):
    def test_split_reply_sentences_removes_actions_and_merges_short_fragments(self):
        text = "*（笑）* 嗯。今天（轻声）我们一起去公园散步！ (whispers) 好呀?\r\n\n We   can walk by the lake; *waves*"

        self.assertEqual(voice_ptt.split_reply_sentences(text), [
            "嗯。今天我们一起去公园散步！ 好呀?\n",
            "We can walk by the lake;",
        ])
        self.assertEqual(voice_ptt.split_reply_sentences("*（笑）* （挥手） (nods) *sighs*"), [])

    @unittest.skipIf(find_spec("numpy") is None, "NumPy is required for tone generation")
    def test_generate_tone_returns_faded_float32_samples_for_each_frequency(self):
        samples, rate = voice_ptt.generate_tone([523.25, 659.25])

        self.assertEqual(rate, 24000)
        samples_per_tone = rate * 65 // 1000
        self.assertEqual(samples.shape, (2 * samples_per_tone,))
        self.assertEqual(samples.dtype.name, "float32")
        for tone in samples.reshape(2, samples_per_tone):
            self.assertEqual(tone[0], 0.0)
            self.assertEqual(tone[-1], 0.0)
            peak = abs(tone).max()
            self.assertGreater(peak, 0.15)
            self.assertLessEqual(peak, 0.160001)

    def test_parse_hotkey_spec_normalizes_supported_hotkeys(self):
        for spec, expected in (
            (" Right-Alt ", {"spec": "right_alt", "key_name": "alt_r", "modifiers": ()}),
            (" Ctrl-Shift Space ", {
                "spec": "ctrl_shift_space", "key_name": "space", "modifiers": ("ctrl", "shift"),
            }),
        ):
            with self.subTest(spec=spec):
                self.assertEqual(voice_ptt.parse_hotkey_spec(spec), expected)

    def test_parse_hotkey_spec_rejects_unknown_hotkey(self):
        with self.assertRaises(ValueError):
            voice_ptt.parse_hotkey_spec("ctrl+q")

    def test_encode_pcm16_wav_writes_mono_pcm_at_requested_rate(self):
        frames = [struct.pack("<h", 123), struct.pack("<h", -456)]
        audio = voice_ptt.encode_pcm16_wav(frames, sample_rate=24000)

        self.assertEqual(audio[:4], b"RIFF")
        self.assertEqual(audio[8:12], b"WAVE")
        with wave.open(io.BytesIO(audio), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getframerate(), 24000)
            self.assertEqual(wav.getnframes(), 2)
            self.assertEqual(wav.readframes(2), b"".join(frames))

    def test_send_voice_clip_posts_wav_and_returns_json(self):
        audio = b"test WAV bytes"
        result = {"ok": True, "transcript": "Hello", "reply": "Hi there"}
        for include_tts, form_value in ((True, "true"), (False, "false")):
            with (
                self.subTest(include_tts=include_tts),
                patch.object(voice_ptt.requests, "post") as post,
            ):
                post.return_value.json.return_value = result

                self.assertEqual(voice_ptt.send_voice_clip(
                    "http://127.0.0.1:8000/", audio, include_tts=include_tts, timeout=12.0,
                ), result)

                post.assert_called_once_with(
                    "http://127.0.0.1:8000/api/voice/chat",
                    files={"file": ("ptt.wav", audio, "audio/wav")},
                    data={"source": "ptt", "include_tts": form_value},
                    timeout=12.0,
                )
                post.return_value.raise_for_status.assert_called_once_with()

    @unittest.skipIf(find_spec("numpy") is None, "NumPy is required for WAV playback decoding")
    def test_decode_audio_for_playback_reads_mono_wav_samples(self):
        audio = voice_ptt.encode_pcm16_wav(
            [struct.pack("<hhhh", -32768, -16384, 0, 16384)], sample_rate=22050,
        )
        samples, rate = voice_ptt.decode_audio_for_playback(audio, "audio/wav; codecs=pcm")

        self.assertEqual(rate, 22050)
        self.assertEqual(samples.dtype.name, "float32")
        self.assertEqual(samples.tolist(), [-1.0, -0.5, 0.0, 0.5])
