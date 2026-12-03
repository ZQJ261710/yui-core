import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import llm, webui_api, webui_store


class FakeQuotaError(RuntimeError):
    def __init__(self, message: str = "429 RESOURCE_EXHAUSTED: quota exceeded", status_code: int = 429):
        super().__init__(message)
        self.status_code = status_code


def fake_completion(text: str = "ok"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=[]), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


class LLMModelFallbackTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(webui_store, CONFIG_PATH=folder / "config.json", ENV_PATH=folder / ".env"))
        llm.clear_model_cooldowns()
        self.addCleanup(llm.clear_model_cooldowns)

    def test_get_fallback_candidates_builds_gemini_ladder_and_respects_custom_chain(self):
        pro_chain = llm.get_fallback_candidates(
            "gemini-2.5-pro", {"auto_fallback": True, "fallback_models": []}
        )
        self.assertEqual(pro_chain[0], "gemini-2.5-pro")
        self.assertIn("gemini-2.5-flash", pro_chain)
        self.assertIn("gemini-2.5-flash-lite", pro_chain)

        newer_pro = llm.get_fallback_candidates(
            "gemini-4-pro-exp", {"auto_fallback": True, "fallback_models": []}
        )
        self.assertEqual(newer_pro[:3], ["gemini-4-pro-exp", "gemini-2.5-pro", "gemini-2.5-flash"])

        prefixed_hydrogen = llm.get_fallback_candidates(
            "models/gemini-4-hydrogen", {"auto_fallback": True, "fallback_models": []}
        )
        self.assertEqual(
            prefixed_hydrogen[:4],
            ["models/gemini-4-hydrogen", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"],
        )

        custom = llm.get_fallback_candidates(
            "gemini-2.5-pro",
            {"auto_fallback": True, "fallback_models": ["gemini-2.5-flash", "gpt-4o-mini", "gemini-2.5-pro"]},
        )
        self.assertEqual(custom, ["gemini-2.5-pro", "gemini-2.5-flash", "gpt-4o-mini"])

        disabled = llm.get_fallback_candidates(
            "gemini-2.5-pro", {"auto_fallback": False, "fallback_models": ["gemini-2.5-flash"]}
        )
        self.assertEqual(disabled, ["gemini-2.5-pro"])

    def test_tracked_completion_downgrades_on_429_cools_down_and_recovers(self):
        webui_store.save_config(
            {"llm": {"model": "gemini-2.5-pro", "auto_fallback": True, "fallback_cooldown_sec": 60}},
            sync_env=False,
        )
        calls: list[str] = []
        fail_first = [True]

        def fake_create(**kwargs):
            model = kwargs["model"]
            calls.append(model)
            if model == "gemini-2.5-pro" and fail_first[0]:
                fail_first[0] = False
                raise FakeQuotaError("Resource exhausted (429)", status_code=429)
            return fake_completion("ok")

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        clock = [1000.0]

        with (
            patch.object(llm.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(llm.process_manager, "add_log"),
            patch.object(llm.token_tracker, "record_usage") as record_usage,
        ):
            # 1st call: 2.5-pro hits 429 -> falls back to 2.5-pro-preview (next in ladder)
            llm._tracked_completion(client, "gemini-2.5-pro", "chat", messages=[])
            self.assertEqual(calls, ["gemini-2.5-pro", "gemini-2.5-pro-preview"])
            self.assertEqual(record_usage.call_args.args[1], "gemini-2.5-pro-preview")

            # 2nd call during cooldown: skips cooled 2.5-pro immediately without wasting an API call
            calls.clear()
            llm._tracked_completion(client, "gemini-2.5-pro", "chat", messages=[])
            self.assertEqual(calls, ["gemini-2.5-pro-preview"])

            # After cooldown expires: retries primary 2.5-pro and succeeds
            clock[0] += 65.0
            calls.clear()
            llm._tracked_completion(client, "gemini-2.5-pro", "chat", messages=[])
            self.assertEqual(calls, ["gemini-2.5-pro"])

    def test_auth_error_does_not_trigger_fallback(self):
        webui_store.save_config(
            {"llm": {"model": "gemini-2.5-pro", "auto_fallback": True, "fallback_models": ["gemini-2.5-flash"]}},
            sync_env=False,
        )
        create = Mock(side_effect=FakeQuotaError("Invalid API key", status_code=401))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        with self.assertRaises(FakeQuotaError):
            llm._tracked_completion(client, "gemini-2.5-pro", "chat", messages=[])
        create.assert_called_once()

    def test_models_prefix_downgrades_on_503_error(self):
        webui_store.save_config(
            {"llm": {"model": "models/gemini-4-hydrogen", "auto_fallback": True}},
            sync_env=False,
        )
        calls: list[str] = []

        def fake_create(**kwargs):
            model = kwargs["model"]
            calls.append(model)
            if model == "models/gemini-4-hydrogen":
                raise RuntimeError("Error code: 503 - model overloaded")
            return fake_completion("ok")

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        with patch.object(llm.process_manager, "add_log"), patch.object(llm.token_tracker, "record_usage"):
            llm._tracked_completion(client, "models/gemini-4-hydrogen", "chat", messages=[])

        self.assertEqual(calls, ["models/gemini-4-hydrogen", "gemini-2.5-pro"])

    def test_config_normalization_and_reset_fallback_route(self):
        cfg = webui_store.save_config(
            {
                "llm": {
                    "model": "gemini-2.5-pro",
                    "auto_fallback": "yes",
                    "fallback_models": "gemini-2.5-flash, gemini-2.5-flash-lite, gemini-2.5-flash",
                    "fallback_cooldown_sec": "10",
                }
            },
            sync_env=False,
        )
        self.assertIs(cfg["llm"]["auto_fallback"], True)
        self.assertEqual(cfg["llm"]["fallback_models"], ["gemini-2.5-flash", "gemini-2.5-flash-lite"])
        self.assertEqual(cfg["llm"]["fallback_cooldown_sec"], 30)

        with llm._runtime_lock:
            llm._MODEL_COOLDOWN_UNTIL["gemini-2.5-pro"] = llm.time.monotonic() + 120.0
            llm._last_active_model = "gemini-2.5-flash"

        app = FastAPI()
        app.include_router(webui_api.router)
        client = self.enterContext(TestClient(app))
        resp = client.post("/api/llm/reset-fallback")
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["health"]["cooled_down_models"], [])
