import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import webui_api, webui_store


async def audio_chunks():
    yield {"type": "audio", "data": b"audio"}


class TTSPreviewTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(webui_store, CONFIG_PATH=folder / "config.json", ENV_PATH=folder / ".env"))
        app = FastAPI()
        app.include_router(webui_api.router)
        self.client = self.enterContext(TestClient(app))
        self.synth = self.enterContext(patch.object(webui_api.edge_tts, "Communicate"))
        self.synth.return_value.stream.side_effect = audio_chunks

    def save_voice(self, voice):
        response = self.client.put("/api/config", json={"tts": {"voice": voice}})
        self.assertEqual(response.status_code, 200)

    def check_preview(self, expected, **settings):
        response = self.client.post("/api/tts/preview", json={"text": "你好", **settings})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"audio")
        self.synth.assert_called_with(text="你好", voice=expected)

    def test_live2d_uses_latest_saved_voice(self):
        for voice in ("zh-CN-YunxiNeural", "ja-JP-NanamiNeural"):
            self.save_voice(voice)
            self.check_preview(voice)

    def test_console_override_only_applies_to_one_preview(self):
        self.save_voice("zh-CN-YunxiNeural")
        self.check_preview("ja-JP-NanamiNeural", voice=" ja-JP-NanamiNeural ")
        for value in (None, "  "):
            with self.subTest(value=value):
                self.check_preview("zh-CN-YunxiNeural", voice=value)

    def test_empty_saved_voice_uses_default(self):
        self.save_voice("  ")
        self.check_preview("zh-CN-XiaoyiNeural")
