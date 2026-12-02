import gc
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

from brain import chat_store, db, llm, main, pc_tools, webui_store


class Live2DChatTests(unittest.TestCase):
    def setUp(self):
        data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(gc.collect)
        self.enterContext(patch.object(db, "DB_PATH", data / "yui.db"))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", data / "chat_history.db"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=data / "webui_config.json", ENV_PATH=data / ".env",
        ))
        self.enterContext(patch.object(pc_tools, "SCREENSHOT_DIR", data / "screenshots"))

    def test_recent_and_incremental_history(self):
        first = chat_store.add_message("user", "Hello")
        watch = chat_store.add_message(
            "assistant", "I see your editor.", source="screen_watch", meta={"scene": "coding"},
        )
        live2d = chat_store.add_message(
            "assistant", "Here is the screenshot.", source="live2d",
            meta={"attachments": [{"type": "image", "filename": "screen.png"}]},
        )

        self.assertEqual(main.chat_history(limit=10), {"messages": [first, watch, live2d]})
        self.assertEqual(main.chat_history(after_id=first["id"]), {"messages": [watch, live2d]})
        self.assertEqual(main.chat_history(after_id=live2d["id"]), {"messages": []})
        self.assertEqual(main.chat_history(limit=0), {"messages": [live2d]})
        self.assertEqual(main.chat_history(limit=0, after_id=0), {"messages": [first]})

    def test_chat_endpoint_persists_live2d_exchange(self):
        db.init_db()
        webui_store.save_config(
            {"life": {"enabled": False}, "memory": {"enabled": False}}, sync_env=False,
        )
        payload = main.ChatPayload(message="What is on my screen?", source="live2d")
        reply = "Your editor is open."
        meta = {
            "tool_trace": [{"tool": "take_screenshot", "status": "executed"}],
            "pending_actions": [{"id": 7, "status": "pending"}],
            "attachments": [{"type": "image", "filename": "screen.png"}],
        }
        with (
            patch.object(llm, "generate_chat_reply_with_tools", return_value={"reply": reply, **meta}),
            patch.object(main.process_manager, "add_log"),
        ):
            result = main.chat_endpoint(payload)

        self.assertEqual(result["reply"], reply)
        for key, value in meta.items():
            self.assertEqual(result[key], value)
        user, assistant = chat_store.get_recent_messages()
        self.assertEqual((user["role"], user["source"], user["content"]), ("user", "live2d", payload.message))
        self.assertEqual((assistant["role"], assistant["source"]), ("assistant", "live2d"))
        self.assertEqual(assistant["content"], reply)
        self.assertEqual(assistant["meta"], meta)
        self.assertEqual(result["assistant_message"], assistant)


class Live2DPageTests(unittest.TestCase):
    def test_html_controls_and_script(self):
        live2d = Path(__file__).resolve().parents[1] / "webui" / "live2d"
        ids = set()

        class IdParser(HTMLParser):
            def handle_starttag(self, tag, attrs):
                ids.update(value for name, value in attrs if name == "id")

        parser = IdParser()
        parser.feed((live2d / "index.html").read_text(encoding="utf-8"))
        parser.close()
        expected = {
            "auto-tts-toggle", "history-toggle", "sleep-toggle", "mode-toggle",
            "history-drawer", "watch-now-btn", "history-close", "history-list",
            "persona-status", "reply-source", "replay-btn", "reply-area", "reply-text",
            "reply-tools", "reply-attachments", "pending-actions", "speech-form",
            "phrase", "speak", "action", "audio-status", "player",
        }
        self.assertEqual(expected - ids, set())
        self.assertTrue((live2d / "test.js").is_file())
