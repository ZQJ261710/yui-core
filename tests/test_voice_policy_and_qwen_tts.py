"""Exercise voice decisions and Qwen synthesis without external services."""

import base64
import binascii
import os
import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import httpx

from brain import qwen_tts, voice_policy


class VoicePolicyTests(unittest.TestCase):
    def setUp(self):
        voice_policy.reset_cooldowns()
        self.addCleanup(voice_policy.reset_cooldowns)

    def decide(self, **overrides):
        return voice_policy.decide_voice_reply(**{
            "reply_text": "今天真不错。", "now": 0.0, "rng": lambda: 0.0, **overrides,
        })

    def test_clean_text_preserves_emphasized_words_and_removes_directions(self):
        self.assertEqual(
            voice_policy.clean_text_for_voice(
                "[动作:开心] 【动作：害羞】 **你好**\n *挥手* __今天__\t`见面` （小声）(再说一遍) "
            ),
            "你好 今天 见面",
        )
        self.assertEqual(voice_policy.clean_text_for_voice("你好（说（轻声）完），世界！"), "你好，世界！")
        self.assertEqual(voice_policy.clean_text_for_voice("先保留 [这句]，再继续。"), "先保留 [这句]，再继续。")

    def test_explicit_voice_keywords(self):
        for keyword in voice_policy.VOICE_REQUEST_KEYWORDS:
            with self.subTest(keyword=keyword):
                self.assertTrue(voice_policy.has_explicit_voice_request(f"可以{keyword}吗？"))
        self.assertFalse(voice_policy.has_explicit_voice_request("我刚才听了语音。"))
        self.assertFalse(voice_policy.has_explicit_voice_request(""))

    def test_unsuitable_content(self):
        for reply in (
            "```python\nprint(1)\n```", "看看 http://example.org", "看看 HTTPS://example.org",
            "看看 www.example.org", "看看 b23.tv/abc", "看看BV1xx411c7mD",
            r"在 C:\Music\song.mp3", "  - 第一项\n\n* 第二项\n3. 第三项",
            "| 名称 | 值 |\n| --- | --- |\n| 甲 | 1 |", "名称|值\n---|---\n甲|1",
        ):
            with self.subTest(reply=reply):
                self.assertTrue(voice_policy.is_unsuitable_for_spontaneous_voice(reply))

        for reply in ("", "我进去看看。\n你先等一下。\n马上回来。", "- 第一项\n- 第二项", "看看BV123"):
            with self.subTest(reply=reply):
                self.assertFalse(voice_policy.is_unsuitable_for_spontaneous_voice(reply))

    def test_high_emotion_labels_actions_and_reply_hints(self):
        for label in ("正在生气", "有点委屈", "害羞", "开心", "激动", "撒娇", "安慰", "晚安"):
            with self.subTest(label=label):
                self.assertTrue(voice_policy.is_high_emotion_moment(emotion_label=label))
        for action in ("angry", "SHY", "happy", "affectionate", "sulky", "sleep"):
            with self.subTest(action=action):
                self.assertTrue(voice_policy.is_high_emotion_moment(action=action))
        for hint in ("晚安", "早安", "抱抱", "哼", "才没有", "MUA", "我想你"):
            with self.subTest(hint=hint):
                self.assertTrue(voice_policy.is_high_emotion_moment(reply_text=f"唔，{hint}。"))
        self.assertFalse(voice_policy.is_high_emotion_moment("平静", "thinking", "今天是星期一。"))

    def test_empty_reply_takes_priority_over_mirror_and_explicit_request(self):
        result = self.decide(
            reply_text="[动作:开心] *挥手* （嘀咕） ** __ ``",
            input_is_voice=True,
            user_text="发语音",
            config={"dual_output": False},
        )
        self.assertEqual(result, {"should_speak": False, "reason": "empty", "spoken_text": "", "dual_output": False})

    def test_voice_sources_and_voice_input_bypass_spontaneous_limits(self):
        for source, input_is_voice in (
            ("ptt", False), ("voice", False), ("mobile_voice", False),
            ("live2d_voice", False), ("webui", True),
        ):
            with self.subTest(source=source):
                voice_policy.reset_cooldowns()
                self.assertEqual(self.decide(source=source, session_key="one", config={"mirror_voice_input": False})[
                    "reason"
                ], "random_short")
                result = self.decide(
                    source=source, input_is_voice=input_is_voice, session_key="one",
                    reply_text="[动作:开心] **链接** https://example.com", user_text="发语音",
                    config={"enabled": False, "max_chars": 1, "dual_output": False},
                )
                self.assertEqual(result, {
                    "should_speak": True, "reason": "voice_mirror",
                    "spoken_text": "链接 https://example.com", "dual_output": False,
                })

    def test_disabled_policy_precedes_explicit_request_if_mirroring_is_off(self):
        result = self.decide(
            input_is_voice=True, user_text="用语音回复", config={"enabled": False, "mirror_voice_input": False},
        )
        self.assertEqual(result, {
            "should_speak": False, "reason": "disabled", "spoken_text": "今天真不错。", "dual_output": True,
        })

    def test_explicit_request_bypasses_spontaneous_limits_without_resetting_cooldown(self):
        self.assertEqual(self.decide(now=0)["reason"], "random_short")
        result = self.decide(now=239, reply_text="https://example.com", user_text="说给我听", config={"max_chars": 1})
        self.assertEqual(result, {
            "should_speak": True, "reason": "explicit_request",
            "spoken_text": "https://example.com", "dual_output": True,
        })
        self.assertEqual(self.decide(now=240)["reason"], "random_short")
        self.assertEqual(self.decide(
            now=241, user_text="发语音", reply_text="https://example.com", config={"explicit_trigger": False},
        )["reason"], "unsuitable_content")

    def test_rejects_unsuitable_content_before_length_and_probability(self):
        rng = Mock()
        result = self.decide(reply_text="```abc```", config={"max_chars": 1}, rng=rng)
        self.assertEqual(result, {
            "should_speak": False, "reason": "unsuitable_content", "spoken_text": "abc", "dual_output": True,
        })
        rng.assert_not_called()

    def test_spontaneous_length_bounds_use_cleaned_text(self):
        for length, reason in ((3, "length_out_of_range"), (4, "random_short"),
                               (68, "random_short"), (69, "length_out_of_range")):
            with self.subTest(length=length):
                result = self.decide(reply_text=f"**{'啊' * length}** [动作:开心]", session_key=str(length))
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["spoken_text"], "啊" * length)

    def test_cooldown_scopes_sessions_and_reset_clears_all_sessions(self):
        self.assertEqual(self.decide(session_key="one")["reason"], "random_short")
        self.assertEqual(self.decide(session_key="two")["reason"], "random_short")
        rng = Mock()
        self.assertEqual(self.decide(source="mobile", session_key="one", now=239, rng=rng)["reason"], "cooldown")
        rng.assert_not_called()
        self.assertEqual(self.decide(session_key="one", now=240)["reason"], "random_short")
        self.assertEqual(self.decide(session_key="two", config={"cooldown_seconds": 0})["reason"], "random_short")

        voice_policy.reset_cooldowns()
        for session in ("one", "two"):
            self.assertEqual(self.decide(session_key=session)["reason"], "random_short")

    def test_spontaneous_cooldown_uses_the_source_and_clock_by_default(self):
        with patch.object(voice_policy.time, "time", return_value=300.0):
            self.assertEqual(self.decide(now=None)["reason"], "random_short")
        self.assertEqual(self.decide(now=301)["reason"], "cooldown")
        self.assertEqual(self.decide(source="discord", now=301)["reason"], "random_short")

    def test_emotion_and_random_probability_thresholds(self):
        self.assertEqual(self.decide(rng=lambda: 0.16)["reason"], "probability_skip")
        self.assertEqual(self.decide(action="sulky", rng=lambda: 0.45)["reason"], "probability_skip")
        self.assertEqual(self.decide(
            action="sulky", rng=lambda: 0.16, config={"emotion_trigger": False},
        )["reason"], "probability_skip")
        self.assertEqual(self.decide(action="sulky", rng=lambda: 0.44)["reason"], "emotion_chime")
        self.assertEqual(self.decide(now=1)["reason"], "cooldown")

        with patch.object(voice_policy.random, "random", return_value=0.15) as rng:
            self.assertEqual(self.decide(session_key="other", rng=object())["reason"], "random_short")
        rng.assert_called_once_with()


class QwenTTSKeyTests(unittest.TestCase):
    def test_key_precedence_and_trimming(self):
        llm = {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "api_key": " llm-key "}
        with patch.dict(os.environ, {"TTS_QWEN_API_KEY": " tts-env ", "DASHSCOPE_API_KEY": " sdk-env "}, clear=True):
            self.assertEqual(qwen_tts.resolve_qwen_tts_api_key({"qwen_api_key": " tts-key "}, llm), "tts-key")
            self.assertEqual(qwen_tts.resolve_qwen_tts_api_key({"qwen_api_key": " "}, llm), "tts-env")
            os.environ["TTS_QWEN_API_KEY"] = " "
            self.assertEqual(qwen_tts.resolve_qwen_tts_api_key({}, llm), "sdk-env")
            del os.environ["DASHSCOPE_API_KEY"]
            self.assertEqual(qwen_tts.resolve_qwen_tts_api_key({}, llm), "llm-key")

    def test_missing_and_unrelated_credentials(self):
        with patch.dict(os.environ, {}, clear=True):
            for llm in (None, {}, {"api_key": "llm-key"}, {"base_url": "https://example.org", "api_key": "llm-key"},
                        {"base_url": "https://dashscope.aliyuncs.com", "api_key": None}):
                with self.subTest(llm=llm):
                    self.assertEqual(qwen_tts.resolve_qwen_tts_api_key({}, llm), "")


class QwenTTSSynthesisTests(unittest.TestCase):
    def setUp(self):
        self.post = self.enterContext(patch.object(qwen_tts.httpx, "post"))
        self.get = self.enterContext(patch.object(qwen_tts.httpx, "get"))

    def install_sdk_mock(self):
        sdk = ModuleType("dashscope")
        tts_v2 = ModuleType("dashscope.audio.tts_v2")
        tts_v2.SpeechSynthesizer = Mock()
        self.enterContext(patch.dict(sys.modules, {
            "dashscope": sdk, "dashscope.audio": ModuleType("dashscope.audio"), "dashscope.audio.tts_v2": tts_v2,
        }))
        return sdk, tts_v2.SpeechSynthesizer

    def test_blank_text_or_key_fails_before_synthesis(self):
        _, synthesizer = self.install_sdk_mock()
        with self.assertRaisesRegex(ValueError, "text"):
            qwen_tts.synthesize_qwen_tts_sync("  \n ", api_key="key")
        with self.assertRaisesRegex(ValueError, "API key"):
            qwen_tts.synthesize_qwen_tts_sync("你好", api_key=" \t ")
        synthesizer.assert_not_called()
        self.post.assert_not_called()

    def test_sdk_defaults_and_riff_audio(self):
        sdk, synthesizer = self.install_sdk_mock()
        synthesizer.return_value.call.return_value = bytearray(b"RIFFwav")
        result = qwen_tts.synthesize_qwen_tts_sync("你好", api_key="  sdk-key  ")
        self.assertEqual(result, (b"RIFFwav", "audio/wav"))
        self.assertIsInstance(result[0], bytes)
        self.assertEqual(sdk.api_key, "sdk-key")
        synthesizer.assert_called_once_with(model="qwen-audio-3.1-tts-flash", voice="anxiaolan_v3.1", speech_rate=1.1)
        synthesizer.return_value.call.assert_called_once_with("你好")
        self.post.assert_not_called()

    def test_sdk_clamps_rate_and_uses_mpeg_for_non_riff_audio(self):
        _, synthesizer = self.install_sdk_mock()
        synthesizer.return_value.call.return_value = b"ID3mp3"
        for rate, expected in ((0.1, 0.5), (1.4, 1.4), (5.0, 2.0)):
            with self.subTest(rate=rate):
                result = qwen_tts.synthesize_qwen_tts_sync(
                    "你好", api_key="key", model="qwen3-tts-flash", voice="Cherry", speech_rate=rate,
                )
                self.assertEqual(result, (b"ID3mp3", "audio/mpeg"))
                synthesizer.assert_called_with(model="qwen3-tts-flash", voice="Cherry", speech_rate=expected)
        self.post.assert_not_called()

    def test_sdk_missing_or_invalid_audio_does_not_trigger_rest(self):
        _, synthesizer = self.install_sdk_mock()
        for audio in (None, b"", bytearray(), "RIFFwav"):
            with self.subTest(audio=audio):
                synthesizer.return_value.call.return_value = audio
                with self.assertRaisesRegex(RuntimeError, "did not return audio"):
                    qwen_tts.synthesize_qwen_tts_sync("你好", api_key="key", model="qwen3-tts-flash")
        synthesizer.return_value.call.side_effect = ImportError("SDK runtime error")
        with self.assertRaisesRegex(ImportError, "SDK runtime error"):
            qwen_tts.synthesize_qwen_tts_sync("你好", api_key="key", model="qwen3-tts-flash")
        self.post.assert_not_called()

    def test_missing_sdk_for_sdk_only_model_reports_install_command(self):
        with patch.dict(sys.modules, {"dashscope": None}):
            with self.assertRaisesRegex(RuntimeError, r"qwen-audio-3\.1-tts-flash.*pip install dashscope"):
                qwen_tts.synthesize_qwen_tts_sync("你好", api_key="key")
        self.post.assert_not_called()

    def test_rest_supports_both_model_prefixes_and_prefers_inline_audio(self):
        for model, audio, mime in (
            ("qwen-tts", b"RIFFwav", "audio/wav"), ("qwen3-tts-flash", b"ID3mp3", "audio/mpeg"),
        ):
            with self.subTest(model=model), patch.dict(sys.modules, {"dashscope": None}):
                self.post.return_value = httpx.Response(200, json={"output": {"audio": {
                    "data": base64.b64encode(audio).decode(), "url": "https://example.org/unused",
                }}}, request=httpx.Request("POST", "https://dashscope.aliyuncs.com"))
                result = qwen_tts.synthesize_qwen_tts_sync(
                    "你好", api_key=" key ", model=model, voice="Serena", timeout=3.0,
                )
                self.assertEqual(result, (audio, mime))
                self.post.assert_called_with(
                    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
                    headers={"Authorization": "Bearer key", "Content-Type": "application/json"},
                    json={"model": model, "input": {"text": "你好", "voice": "Serena"}}, timeout=3.0,
                )
        self.get.assert_not_called()

    def test_rest_download_uses_audio_content_type_or_identifies_bytes(self):
        url = "https://example.org/speech"
        self.post.return_value = httpx.Response(200, json={"output": {"audio": {"url": url}}},
                                                request=httpx.Request("POST", "https://dashscope.aliyuncs.com"))
        for audio, header, mime in (
            (b"RIFFwav", "application/octet-stream", "audio/wav"),
            (b"ID3mp3", "application/octet-stream", "audio/mpeg"),
            (b"OggSdata", "Audio/Ogg; codecs=opus", "audio/ogg"),
        ):
            with self.subTest(header=header, audio=audio), patch.dict(sys.modules, {"dashscope": None}):
                self.get.return_value = httpx.Response(200, content=audio, request=httpx.Request("GET", url),
                                                       headers={"Content-Type": header})
                result = qwen_tts.synthesize_qwen_tts_sync("你好", api_key="key", model="qwen-tts", timeout=8.0)
                self.assertEqual(result, (audio, mime))
                self.get.assert_called_with(url, timeout=8.0)

    def test_rest_rejects_missing_empty_or_invalid_audio(self):
        url = "https://example.org/speech"
        self.get.return_value = httpx.Response(200, content=b"", request=httpx.Request("GET", url))
        for payload, error in (
            ({}, RuntimeError), ({"output": {"audio": {"url": url}}}, RuntimeError),
            ({"output": {"audio": {"data": "!"}}}, binascii.Error),
        ):
            with self.subTest(payload=payload), patch.dict(sys.modules, {"dashscope": None}):
                self.post.return_value = httpx.Response(200, json=payload,
                                                        request=httpx.Request("POST", "https://dashscope.aliyuncs.com"))
                with self.assertRaises(error):
                    qwen_tts.synthesize_qwen_tts_sync("你好", api_key="key", model="qwen-tts")

    def test_rest_raises_for_failed_generation_or_download(self):
        url = "https://example.org/speech"
        generation = httpx.Request("POST", "https://dashscope.aliyuncs.com")
        with patch.dict(sys.modules, {"dashscope": None}):
            self.post.return_value = httpx.Response(401, request=generation)
            with self.assertRaises(httpx.HTTPStatusError) as error:
                qwen_tts.synthesize_qwen_tts_sync("你好", api_key="key", model="qwen-tts")
            self.assertEqual(error.exception.response.status_code, 401)
            self.get.assert_not_called()

            self.post.return_value = httpx.Response(200, json={"output": {"audio": {"url": url}}}, request=generation)
            self.get.return_value = httpx.Response(404, request=httpx.Request("GET", url))
            with self.assertRaises(httpx.HTTPStatusError) as error:
                qwen_tts.synthesize_qwen_tts_sync("你好", api_key="key", model="qwen-tts")
            self.assertEqual(error.exception.response.status_code, 404)


class QwenTTSAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_synthesis_passes_arguments_to_a_worker_thread(self):
        with patch.object(qwen_tts.asyncio, "to_thread", return_value=(b"RIFFwav", "audio/wav")) as to_thread:
            result = await qwen_tts.synthesize_qwen_tts(
                "你好", api_key="key", model="qwen3-tts-flash", voice="Serena", speech_rate=1.3, timeout=6.0,
            )
        self.assertEqual(result, (b"RIFFwav", "audio/wav"))
        to_thread.assert_awaited_once_with(
            qwen_tts.synthesize_qwen_tts_sync, "你好", api_key="key", model="qwen3-tts-flash",
            voice="Serena", speech_rate=1.3, timeout=6.0,
        )
