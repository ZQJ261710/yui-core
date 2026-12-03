import base64
import io
import re
import struct
import subprocess
import tempfile
import unittest
import wave
from importlib.util import find_spec
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import main, stt, webui_api, webui_store
from brain.process_manager import process_manager
from probe_pc import voice_ptt


class SpeechToTextTests(unittest.IsolatedAsyncioTestCase):
    async def test_transcribe_audio_selects_provider(self):
        audio = b"test audio"
        openai_llm = {"api_key": "test-key", "base_url": "https://api.openai.com/v1"}
        deepseek_llm = {"api_key": "test-key", "base_url": "https://api.deepseek.com"}
        other_llm = {"api_key": "test-key", "base_url": "https://example.test/deepseek.com"}
        auto = {"stt_provider": "auto"}
        for voice, tts, llm, platform, expected in (
            ({**auto, "gemini_api_key": "test-key"}, {}, openai_llm, "nt", "gemini"),
            (auto, {"gemini_api_key": "test-key"}, openai_llm, "nt", "gemini"),
            ({**auto, "stt_api_key": "test-key"}, {}, deepseek_llm, "nt", "openai"),
            (auto, {}, openai_llm, "nt", "openai"),
            (auto, {}, other_llm, "nt", "openai"),
            (auto, {}, deepseek_llm, "nt", "windows"),
            (auto, {}, {}, "nt", "windows"),
            (auto, {}, {}, "posix", "openai"),
            ({"stt_provider": "openai", "gemini_api_key": "test-key"}, {}, {}, "nt", "openai"),
            ({"stt_provider": "gemini"}, {}, {}, "nt", "gemini"),
            ({"stt_provider": "windows", "gemini_api_key": "test-key"}, {}, openai_llm, "nt", "windows"),
        ):
            with (
                self.subTest(voice=voice, tts=tts, llm=llm, platform=platform),
                patch.object(stt, "os", SimpleNamespace(name=platform)),
                patch.object(stt, "transcribe_with_gemini", return_value="Gemini text") as gemini,
                patch.object(stt, "transcribe_with_openai", return_value="OpenAI text") as openai,
                patch.object(stt, "transcribe_with_windows_speech", return_value="Windows text") as windows,
            ):
                result = await stt.transcribe_audio(audio, cfg={"voice": voice, "tts": tts, "llm": llm})

                self.assertEqual(result["provider"], expected)
                for provider, transcribe in (("gemini", gemini), ("openai", openai), ("windows", windows)):
                    if provider == expected:
                        transcribe.assert_awaited_once()
                        self.assertEqual(result["text"], transcribe.return_value)
                    else:
                        transcribe.assert_not_called()
                if expected == "windows":
                    self.assertEqual(result["model"], "windows-system-speech")
                    windows.assert_awaited_once_with(audio, "audio/wav", "zh")

    async def test_transcribe_audio_selects_gemini_for_google_llm_url(self):
        audio = b"test audio"
        cfg = {
            "voice": {"stt_provider": "auto"},
            "llm": {"api_key": "llm-key", "base_url": "https://generativelanguage.googleapis.com/v1beta"},
        }
        with (
            patch.object(stt, "transcribe_with_gemini", return_value="Gemini text") as gemini,
            patch.object(stt, "transcribe_with_openai") as openai,
        ):
            result = await stt.transcribe_audio(audio, cfg=cfg)

        self.assertEqual(result, {"text": "Gemini text", "provider": "gemini", "model": "gemini-2.5-flash"})
        gemini.assert_awaited_once_with(audio, "audio/wav", "gemini-2.5-flash", "llm-key", "zh")
        openai.assert_not_called()

    async def test_transcribe_audio_retries_google_llm_key_after_gemini_401(self):
        audio = b"test audio"
        cfg = {
            "voice": {"stt_provider": "auto", "gemini_api_key": " voice-key "},
            "tts": {"gemini_api_key": "voice-key"},
            "llm": {"api_key": " llm-key ", "base_url": "https://generativelanguage.googleapis.com/v1beta"},
        }
        request = stt.httpx.Request(
            "POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        )
        error = stt.httpx.HTTPStatusError(
            "Unauthorized", request=request, response=stt.httpx.Response(401, request=request),
        )
        with (
            patch.object(stt, "transcribe_with_gemini", side_effect=[error, "Gemini text"]) as gemini,
            patch.object(stt, "transcribe_with_windows_speech") as windows,
        ):
            result = await stt.transcribe_audio(audio, cfg=cfg)

        self.assertEqual(result, {"text": "Gemini text", "provider": "gemini", "model": "gemini-2.5-flash"})
        self.assertEqual(gemini.await_args_list, [
            call(audio, "audio/wav", "gemini-2.5-flash", "voice-key", "zh"),
            call(audio, "audio/wav", "gemini-2.5-flash", "llm-key", "zh"),
        ])
        windows.assert_not_called()

    async def test_gemini_failure_falls_back_only_in_auto_mode_on_windows(self):
        audio = b"test audio"
        request = stt.httpx.Request("POST", "https://example.test/generateContent")
        error = stt.httpx.HTTPStatusError(
            "Gemini unavailable", request=request, response=stt.httpx.Response(503, request=request),
        )
        for configured_provider, platform, fallback in (
            ("auto", "nt", True),
            ("gemini", "nt", False),
            ("auto", "posix", False),
        ):
            cfg = {"voice": {"stt_provider": configured_provider, "gemini_api_key": "test-key"}}
            with (
                self.subTest(provider=configured_provider, platform=platform),
                patch.object(stt, "os", SimpleNamespace(name=platform)),
                patch.object(stt, "transcribe_with_gemini", side_effect=error) as gemini,
                patch.object(stt, "transcribe_with_windows_speech", return_value="Windows text") as windows,
                patch.object(process_manager, "add_log") as add_log,
            ):
                if fallback:
                    self.assertEqual(await stt.transcribe_audio(audio, cfg=cfg, language="en"), {
                        "text": "Windows text", "provider": "windows", "model": "windows-system-speech",
                    })
                    windows.assert_awaited_once_with(audio, "audio/wav", "en")
                    add_log.assert_called_once_with(
                        "brain",
                        "[STT WARN] gemini 识别失败 (HTTPStatusError)，已自动回退到 Windows 本机语音识别",
                    )
                else:
                    with self.assertRaises(stt.httpx.HTTPStatusError) as raised:
                        await stt.transcribe_audio(audio, cfg=cfg, language="en")
                    self.assertIs(raised.exception, error)
                    windows.assert_not_called()
                    add_log.assert_not_called()
                gemini.assert_awaited_once()

    async def test_transcribe_with_windows_speech_reads_utf8_and_cleans_up_wav(self):
        audio = b"RIFF test audio"
        for stdout, returncode, expected in (
            ("  你好，世界。  ", 0, "你好，世界。"),
            (" （静音） ", 0, ""),
            ("", 3, "Windows 未安装 System.Speech 语音识别器"),
        ):
            wav_paths = []

            def run(args, **kwargs):
                self.assertEqual(args[:3], ["powershell", "-NoProfile", "-Command"])
                script = args[3]
                self.assertIn("[Console]::OutputEncoding = [System.Text.Encoding]::UTF8", script)
                self.assertIn(".Culture.Name -eq 'zh-CN'", script)
                self.assertEqual(kwargs, {
                    "capture_output": True, "text": True, "encoding": "utf-8",
                    "errors": "replace", "timeout": 30,
                })
                encoded_path = re.search(r"FromBase64String\('([^']+)'\)", script).group(1)
                wav_path = Path(base64.b64decode(encoded_path).decode("utf-8"))
                wav_paths.append(wav_path)
                self.assertEqual(wav_path.read_bytes(), audio)
                return subprocess.CompletedProcess(args, returncode, stdout, "")

            with (
                self.subTest(stdout=stdout, returncode=returncode),
                patch.object(stt, "os", SimpleNamespace(name="nt")),
                patch.object(stt.subprocess, "run", side_effect=run) as process,
            ):
                if returncode:
                    with self.assertRaisesRegex(ValueError, re.escape(expected)):
                        await stt.transcribe_with_windows_speech(audio)
                else:
                    self.assertEqual(await stt.transcribe_with_windows_speech(audio), expected)

                process.assert_called_once()
                [wav_path] = wav_paths
                self.assertFalse(wav_path.exists())

    async def test_transcribe_with_windows_speech_catches_invalid_operation_in_recognition_loop(self):
        with (
            patch.object(stt, "os", SimpleNamespace(name="nt")),
            patch.object(stt.subprocess, "run", return_value=subprocess.CompletedProcess(
                ["powershell"], 0, "Hello", "",
            )) as process,
        ):
            await stt.transcribe_with_windows_speech(b"RIFF test audio")

        script = process.call_args.args[0][3]
        self.assertIn(
            "    while ($true) {\n"
            "        try {\n"
            "            $res = $rec.Recognize()\n"
            "        } catch [System.InvalidOperationException] {\n"
            "            break\n"
            "        }\n"
            "        if ($null -eq $res) { break }\n"
            "        if ($res.Text) { $parts += $res.Text }\n"
            "    }\n",
            script,
        )

    async def test_transcribe_with_windows_speech_rejects_non_windows(self):
        with (
            patch.object(stt, "os", SimpleNamespace(name="posix")),
            patch.object(stt.subprocess, "run") as process,
        ):
            with self.assertRaisesRegex(ValueError, "Windows 本机离线语音识别仅支持 Windows 系统"):
                await stt.transcribe_with_windows_speech(b"RIFF test audio")
        process.assert_not_called()

    async def test_convert_to_wav_rewrites_ffmpeg_pipe_header(self):
        frames = b"\x00\x00\x01\x00"
        stream = io.BytesIO()
        with wave.open(stream, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(frames)
        expected = stream.getvalue()
        piped = bytearray(expected)
        struct.pack_into("<I", piped, 4, 0xFFFFFFFF)
        struct.pack_into("<I", piped, 40, 0xFFFFFFFF)

        with (
            patch.object(stt.shutil, "which", return_value="ffmpeg"),
            patch.object(stt.subprocess, "run", return_value=subprocess.CompletedProcess(
                ["ffmpeg"], 0, bytes(piped), b"",
            )) as process,
        ):
            result = await stt._convert_to_wav(b"test audio")

        self.assertEqual(result, expected)
        process.assert_called_once_with(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-f", "wav", "-ac", "1", "-ar", "16000", "pipe:1"],
            input=b"test audio", capture_output=True, timeout=30,
        )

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

    async def test_transcribe_with_gemini_retries_fallback_model_on_404(self):
        base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        primary_url = f"{base_url}/gemini-2.5-flash:generateContent"
        fallback_url = f"{base_url}/gemini-3.5-flash-lite:generateContent"
        missing = stt.httpx.Response(404, request=stt.httpx.Request("POST", primary_url))
        success = stt.httpx.Response(200, request=stt.httpx.Request("POST", fallback_url), json={
            "candidates": [{"content": {"parts": [{"text": " Hello "}]}}],
        })
        with patch.object(stt.httpx, "AsyncClient") as client:
            session = client.return_value.__aenter__.return_value
            session.post = AsyncMock(side_effect=[missing, success])

            result = await stt.transcribe_with_gemini(b"test audio", "audio/wav", "gemini-2.5-flash", "test-key")

        self.assertEqual(result, "Hello")
        primary, fallback = session.post.await_args_list
        self.assertEqual((primary.args, fallback.args), ((primary_url,), (fallback_url,)))
        self.assertEqual(primary.kwargs["headers"], {"x-goog-api-key": "test-key"})
        self.assertEqual(fallback.kwargs, primary.kwargs)

    async def test_transcribe_with_gemini_retries_fallback_model_on_timeout(self):
        base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        primary_url = f"{base_url}/gemini-2.5-flash:generateContent"
        fallback_url = f"{base_url}/gemini-3.5-flash-lite:generateContent"
        timeout_err = stt.httpx.ReadTimeout("timed out", request=stt.httpx.Request("POST", primary_url))
        success = stt.httpx.Response(200, request=stt.httpx.Request("POST", fallback_url), json={
            "candidates": [{"content": {"parts": [{"text": " Hello "}]}}],
        })
        with patch.object(stt.httpx, "AsyncClient") as client:
            session = client.return_value.__aenter__.return_value
            session.post = AsyncMock(side_effect=[timeout_err, success])

            result = await stt.transcribe_with_gemini(b"test audio", "audio/wav", "gemini-2.5-flash", "test-key")

        self.assertEqual(result, "Hello")
        primary, fallback = session.post.await_args_list
        self.assertEqual((primary.args, fallback.args), ((primary_url,), (fallback_url,)))

    async def test_transcribe_with_gemini_fails_without_model_retry_on_401(self):
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        response = stt.httpx.Response(401, request=stt.httpx.Request("POST", url))
        with patch.object(stt.httpx, "AsyncClient") as client:
            session = client.return_value.__aenter__.return_value
            session.post = AsyncMock(return_value=response)

            with self.assertRaises(stt.httpx.HTTPStatusError) as raised:
                await stt.transcribe_with_gemini(b"test audio", "audio/wav", "gemini-2.5-flash", "test-key")

        self.assertIs(raised.exception.response, response)
        session.post.assert_awaited_once()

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
            "web_browser_stt": True,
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
            "web_browser_stt": "off",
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
            "web_browser_stt": False,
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

    def test_voice_config_persists_windows_provider(self):
        webui_store.save_config({"voice": {"stt_provider": " Windows "}}, sync_env=False)

        self.assertEqual(webui_store.get_voice_config()["stt_provider"], "windows")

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

    def test_play_cue_returns_while_playback_is_still_running(self):
        play_started = Event()
        finish_playback = Event()
        playback_lock = Lock()
        samples = object()

        def slow_play(*args, **kwargs):
            play_started.set()
            finish_playback.wait(timeout=5)

        sounddevice = SimpleNamespace(play=Mock(side_effect=slow_play))
        with (
            patch.object(voice_ptt, "_PLAYBACK_LOCK", playback_lock),
            patch.object(voice_ptt, "generate_tone", return_value=(samples, 24000)) as generate_tone,
        ):
            try:
                voice_ptt._play_cue(sounddevice, "start")
                self.assertTrue(play_started.wait(timeout=5))
                self.assertTrue(playback_lock.locked())
                voice_ptt._play_cue(sounddevice, "stop")
            finally:
                finish_playback.set()
                released = playback_lock.acquire(timeout=5)
                if released:
                    playback_lock.release()

            self.assertTrue(released)
            generate_tone.assert_called_once_with(voice_ptt._CUE_FREQUENCIES["start"])
            sounddevice.play.assert_called_once_with(samples, samplerate=24000, blocking=True)

    def test_parse_hotkey_spec_normalizes_supported_hotkeys(self):
        for spec, expected in (
            (" Right-Alt ", {"spec": "right_alt", "key_name": "alt_r", "modifiers": ()}),
            (" Ctrl-Shift Space ", {
                "spec": "ctrl_shift_space", "key_name": "space", "modifiers": ("ctrl", "shift"),
            }),
            (" Right Ctrl ", {"spec": "right_ctrl", "key_name": "ctrl_r", "modifiers": ()}),
            (" Caps Lock ", {"spec": "caps_lock", "key_name": "caps_lock", "modifiers": ()}),
            (" Mouse-X1 ", {"spec": "mouse_x1", "key_name": "f13", "modifiers": ()}),
            (" Mouse-X2 ", {"spec": "mouse_x2", "key_name": "f14", "modifiers": ()}),
        ):
            with self.subTest(spec=spec):
                self.assertEqual(voice_ptt.parse_hotkey_spec(spec), expected)

    def test_parse_hotkey_spec_rejects_unknown_hotkey(self):
        with self.assertRaises(ValueError):
            voice_ptt.parse_hotkey_spec("ctrl+q")

    def test_win32_hotkeys_require_the_high_bit_for_each_key_group(self):
        for hotkey, held_keys in (
            ("right_alt", (0xA5,)),
            ("f8", (0x77,)),
            ("ctrl_shift_space", (0xA2, 0xA0, 0x20)),
            ("right_ctrl", (0xA3,)),
            ("caps_lock", (0x14,)),
            ("mouse_x1", (0x05,)),
            ("mouse_x2", (0x06,)),
        ):
            with self.subTest(hotkey=hotkey):
                spec = voice_ptt.parse_hotkey_spec(hotkey)
                states = dict.fromkeys(held_keys, 0x0001)

                def get_key_state(vk):
                    return states.get(vk, 0)

                self.assertFalse(voice_ptt.is_win32_hotkey_active(spec, get_key_state))
                states.update(dict.fromkeys(held_keys, 0x8000))
                self.assertTrue(voice_ptt.is_win32_hotkey_active(spec, get_key_state))
                if hotkey == "right_alt":
                    states[0xA2] = 0x8000  # AltGr can also report Left Ctrl.
                    self.assertTrue(voice_ptt.is_win32_hotkey_active(spec, get_key_state))
                states[held_keys[0]] = 0x0001
                self.assertFalse(voice_ptt.is_win32_hotkey_active(spec, get_key_state))

    def test_mouse_hotkeys_resolve_without_pynput_function_keys(self):
        keyboard = SimpleNamespace(Key=SimpleNamespace())
        for hotkey, vk in (("mouse_x1", 0x05), ("mouse_x2", 0x06)):
            with self.subTest(hotkey=hotkey):
                spec = voice_ptt.parse_hotkey_spec(hotkey)
                self.assertEqual(voice_ptt._resolve_hotkey(keyboard, spec), (set(), (), {vk}))

    def test_right_alt_matches_pynput_alt_gr_and_virtual_key(self):
        keyboard = SimpleNamespace(Key=SimpleNamespace(alt_r=object(), alt_gr=object()))
        spec = voice_ptt.parse_hotkey_spec("right_alt")
        targets, modifiers, target_vks = voice_ptt._resolve_hotkey(keyboard, spec)

        self.assertEqual(modifiers, ())
        for key in (
            keyboard.Key.alt_r,
            keyboard.Key.alt_gr,
            SimpleNamespace(vk=0xA5),
            SimpleNamespace(value=SimpleNamespace(vk=0xA5)),
        ):
            with self.subTest(key=key):
                self.assertTrue(voice_ptt._key_matches_target(key, targets, target_vks))
        self.assertFalse(voice_ptt._key_matches_target(Mock(spec=["vk"], vk=0xA4), targets, target_vks))

    @unittest.skipIf(find_spec("numpy") is None, "NumPy is required for PCM resampling")
    def test_resample_pcm16_frames_downsamples_and_preserves_signal(self):
        raw = struct.pack("<441h", *range(-22000, 22001, 100))
        frames = [raw[:400], raw[400:]]

        resampled = voice_ptt.resample_pcm16_frames(frames, src_rate=44100, dst_rate=16000)

        self.assertEqual(len(resampled), 1)
        self.assertEqual(len(resampled[0]), 160 * 2)
        samples = struct.unpack("<160h", resampled[0])
        self.assertEqual((samples[0], samples[-1]), (-22000, 22000))
        self.assertAlmostEqual(samples[80], 138, delta=1)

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
