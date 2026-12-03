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


def fake_completion(text: str = "ok", *, tool_calls=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=tool_calls or []),
                finish_reason="tool_calls" if tool_calls else "stop",
            )
        ],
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
        self.assertEqual(
            newer_pro,
            [
                "gemini-4-pro-exp",
                "gemini-3.6-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-2.5-pro",
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-2.0-flash",
                "gemini-2.0-flash-lite",
            ],
        )

        bare_hydrogen = llm.get_fallback_candidates(
            "gemini-4-hydrogen", {"auto_fallback": True, "fallback_models": []}
        )

        prefixed_hydrogen = llm.get_fallback_candidates(
            "models/gemini-4-hydrogen", {"auto_fallback": True, "fallback_models": []}
        )
        self.assertEqual(
            prefixed_hydrogen[:4],
            ["models/gemini-4-hydrogen", "models/gemini-4-carbon", "models/gemini-4-neon", "models/gemini-4-argon"],
        )
        self.assertEqual(prefixed_hydrogen, [f"models/{model}" for model in bare_hydrogen])

        custom = llm.get_fallback_candidates(
            "gemini-2.5-pro",
            {
                "auto_fallback": True,
                "fallback_models": [
                    "models/gemini-2.5-flash", "gemini-2.5-flash", "gpt-4o-mini", "models/GEMINI-2.5-PRO",
                ],
            },
        )
        self.assertEqual(custom, ["gemini-2.5-pro", "models/gemini-2.5-flash", "gpt-4o-mini"])

        disabled = llm.get_fallback_candidates(
            "gemini-2.5-pro", {"auto_fallback": False, "fallback_models": ["gemini-2.5-flash"]}
        )
        self.assertEqual(disabled, ["gemini-2.5-pro"])

    def test_unlisted_gemini_flash_and_lite_models_fall_back_within_their_tiers(self):
        cfg = {"auto_fallback": True}
        for tier, expected_tail in (
            ("flash", [
                "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite",
                "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.0-flash-lite",
            ]),
            ("flash-lite", ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.0-flash-lite"]),
        ):
            with self.subTest(tier=tier):
                primary = f"models/gemini-4-{tier}-exp"
                self.assertEqual(
                    llm.get_fallback_candidates(primary, cfg),
                    [primary, *(f"models/{model}" for model in expected_tail)],
                )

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
            # 1st call: 2.5-pro hits 429 -> falls back to 2.5-flash (next in ladder)
            llm._tracked_completion(client, "gemini-2.5-pro", "chat", messages=[])
            self.assertEqual(calls, ["gemini-2.5-pro", "gemini-2.5-flash"])
            self.assertEqual(record_usage.call_args.args[1], "gemini-2.5-flash")

            # 2nd call during cooldown: skips cooled 2.5-pro immediately without wasting an API call
            calls.clear()
            llm._tracked_completion(client, "gemini-2.5-pro", "chat", messages=[])
            self.assertEqual(calls, ["gemini-2.5-flash"])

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

        self.assertEqual(calls, ["models/gemini-4-hydrogen", "models/gemini-4-carbon"])

    def generate_tool_reply(self, create, tool_executor):
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with (
            patch.object(llm, "_get_client", return_value=client),
            patch.object(llm, "_get_model", return_value="models/gemini-4-hydrogen"),
            patch.object(llm, "_build_static_system_prompt", return_value="Test persona"),
            patch.object(llm.device_hub, "get_active_device_summary", return_value=""),
            patch.object(llm.process_manager, "add_log"),
            patch.object(llm.token_tracker, "record_usage"),
        ):
            return llm.generate_chat_reply_with_tools(
                "Check the desktop", [], None, [], time_context="Test time",
                tools=[{"type": "function", "function": {"name": "check_pc"}}],
                tool_executor=tool_executor,
            )

    def test_tool_reply_preserves_signatures_and_uses_the_same_fallback_model(self):
        webui_store.save_config(
            {"llm": {"auto_fallback": True, "fallback_cooldown_sec": 30}}, sync_env=False
        )
        extra_content = {"google": {"thought_signature": "sig-abc"}}
        message_extra = {"google": {"thought_signature": "sig-message"}}
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="check_pc", arguments="{}", thought_signature="sig-function"),
            extra_content=extra_content,
        )
        tool_response = fake_completion("", tool_calls=[tool_call])
        tool_response.choices[0].message.model_dump = Mock(return_value={"extra_content": message_extra})
        create = Mock(side_effect=[FakeQuotaError(), tool_response, fake_completion("Finished")])
        clock = [1000.0]

        def finish_tool(name, arguments):
            # The primary cooldown expires before round two, within the tool budget.
            clock[0] += 31.0
            return {"ok": True}

        with patch.object(llm.time, "monotonic", side_effect=lambda: clock[0]):
            result = self.generate_tool_reply(create, finish_tool)

        self.assertEqual(result["reply"], "Finished")
        self.assertEqual(
            [call.kwargs["model"] for call in create.call_args_list],
            ["models/gemini-4-hydrogen", "models/gemini-4-carbon", "models/gemini-4-carbon"],
        )
        second_round = create.call_args.kwargs
        self.assertEqual(second_round["tool_choice"], "auto")
        assistant_turn, tool_turn = second_round["messages"][-2:]
        self.assertEqual(assistant_turn["extra_content"], message_extra)
        self.assertEqual(
            assistant_turn["tool_calls"],
            [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "check_pc", "arguments": "{}", "thought_signature": "sig-function"},
                "extra_content": extra_content,
            }],
        )
        self.assertEqual(tool_turn["tool_call_id"], "call-1")

    def test_tool_call_serializer_reads_provider_metadata_from_model_dump_and_extras(self):
        extra_content = {"google": {"thought_signature": "sig-abc"}}
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="check_pc", arguments=""),
            model_extra={"thought_signature": "sig-call"},
            model_dump=Mock(return_value={
                "extra_content": extra_content,
                "function": {"thought_signature": "sig-function"},
            }),
        )
        self.assertEqual(
            llm._serialize_assistant_tool_call(tool_call),
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "check_pc", "arguments": "{}", "thought_signature": "sig-function"},
                "extra_content": extra_content,
                "thought_signature": "sig-call",
            },
        )

    def test_tool_reply_strips_tool_turns_when_later_round_rejects_tools(self):
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="check_pc", arguments="{}"),
        )
        create = Mock(side_effect=[
            fake_completion("Checking", tool_calls=[tool_call]),
            FakeQuotaError("Function calling unsupported", status_code=400),
            fake_completion("Plain reply"),
        ])
        tool_executor = Mock(return_value={"ok": True})

        result = self.generate_tool_reply(create, tool_executor)

        self.assertEqual(result["reply"], "Plain reply")
        self.assertEqual(create.call_count, 3)
        tool_executor.assert_called_once_with("check_pc", {})
        self.assertEqual(create.call_args_list[1].kwargs["messages"][-1]["role"], "tool")
        plain_request = create.call_args.kwargs
        self.assertEqual(plain_request["model"], "models/gemini-4-hydrogen")
        self.assertNotIn("tools", plain_request)
        self.assertNotIn("tool_choice", plain_request)
        self.assertEqual([msg["role"] for msg in plain_request["messages"]], ["system", "user", "assistant"])
        self.assertEqual(plain_request["messages"][-1], {"role": "assistant", "content": "Checking"})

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

    def test_timeout_triggers_fallback_and_excludes_fallback_latency_from_tool_budget(self):
        webui_store.save_config(
            {"llm": {"model": "gemini-4-hydrogen", "auto_fallback": True}},
            sync_env=False,
        )
        tool_call = SimpleNamespace(
            id="call_1",
            type="function",
            function=SimpleNamespace(name="pc_system_info", arguments="{}"),
        )
        round_num = [0]

        clock = [100.0]

        def fake_create(**kwargs):
            if kwargs["model"] == "gemini-4-hydrogen":
                clock[0] += 20.0  # Simulate 20s fallback latency during initial completion
                raise TimeoutError("Read timed out")
            round_num[0] += 1
            if round_num[0] == 1:
                return fake_completion("", tool_calls=[tool_call])
            return fake_completion("Real CPU info from tool")

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        executed = []
        with (
            patch.object(llm, "_get_client", return_value=client),
            patch.object(llm, "_get_llm_settings", return_value=("k", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-4-hydrogen")),
            patch.object(llm.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(llm.process_manager, "add_log"),
            patch.object(llm.token_tracker, "record_usage"),
        ):
            res = llm.generate_chat_reply_with_tools(
                user_message="check pc",
                history=[],
                summary=None,
                recent_logs=[],
                tools=[{"type": "function", "function": {"name": "pc_system_info"}}],
                tool_executor=lambda n, a: executed.append(n) or {"ok": True, "status": "executed", "summary": "sys"},
                max_tool_budget_sec=5.0,
            )

        self.assertEqual(executed, ["pc_system_info"])
        self.assertEqual(res["reply"], "Real CPU info from tool")
