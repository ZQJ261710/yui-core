"""Async tests for LLMClient tool execution, DeepSeek DSML recovery, SSE streaming, and usage."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from kernel.config import load_config
from kernel.llm import LLMClient
from kernel.storage import KernelDatabase, KernelRepository


class _FakeCompletions:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return await self._handler(kwargs, len(self.calls))


class _FakeAsyncClient:
    def __init__(self, handler):
        self.chat = SimpleNamespace(completions=_FakeCompletions(handler))


class TestLLMClientAndDSML(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = KernelDatabase(Path(self._tmp.name) / "kernel.db")
        self.repo = KernelRepository(self.db)
        self.cfg = load_config(
            env={"LLM_API_KEY": "test-key", "LLM_MODEL": "deepseek-chat", "YUI_TIMEZONE": "Europe/Madrid"},
            load_env_file=False,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_dsml_leaked_tool_call_recovery_and_action_stripping(self) -> None:
        async def handler(kwargs, call_no):
            if call_no == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=(
                                    "我帮你查一下~<｜DSML｜function_calls>"
                                    "<｜DSML｜invoke name=\"get_market_ticker\">"
                                    "<｜DSML｜parameter name=\"symbol\" string=\"true\">BTC</｜DSML｜parameter>"
                                    "</｜DSML｜invoke></｜DSML｜function_calls>"
                                ),
                                tool_calls=None,
                            )
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=120,
                        completion_tokens=30,
                        prompt_cache_hit_tokens=96,
                        total_tokens=150,
                    ),
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="[动作:开心] BTC 现在大约 95000 USDT 哦。",
                            tool_calls=None,
                        )
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=180,
                    completion_tokens=20,
                    prompt_cache_hit_tokens=120,
                    total_tokens=200,
                ),
            )

        client = LLMClient(self.cfg, repo=self.repo, primary_client=_FakeAsyncClient(handler))
        executed = []

        async def tool_exec(name: str, args: dict):
            executed.append((name, args))
            return {"ok": True, "status": "executed", "summary": "查询 BTC", "price": 95000}

        res = await client.complete_with_tools(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "BTC多少钱"}],
            tools=[{"type": "function", "function": {"name": "get_market_ticker", "parameters": {}}}],
            tool_executor=tool_exec,
            user_id="owner",
            channel="lingyuan_study",
            is_background=False,
        )

        self.assertEqual(executed, [("get_market_ticker", {"symbol": "BTC"})])
        self.assertEqual(res["reply"], "BTC 现在大约 95000 USDT 哦。")
        self.assertEqual(res["action"], "happy")
        self.assertEqual(res["usage"]["cached_tokens"], 216)

        stats = self.repo.get_usage_stats(scope="day", user_id="owner")
        self.assertEqual(stats["requests"], 2)
        self.assertEqual(stats["cached_tokens"], 216)
        self.assertEqual(stats["background_requests"], 0)

    async def test_pure_dsml_recovery_pass_when_terminal_step_has_no_text(self) -> None:
        async def handler(kwargs, call_no):
            if call_no == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="<|DSML|invoke name=\"unknown\"></|DSML|invoke>",
                                tool_calls=None,
                            )
                        )
                    ],
                    usage=None,
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="[动作:思考] 我查好啦。", tool_calls=None)
                    )
                ],
                usage=None,
            )

        client = LLMClient(self.cfg, repo=self.repo, primary_client=_FakeAsyncClient(handler))
        res = await client.complete_with_tools(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            tools=None,
            tool_executor=None,
        )
        self.assertEqual(res["reply"], "我查好啦。")
        self.assertEqual(res["action"], "thinking")

    async def test_sse_streaming_with_tools_and_split_action_tag(self) -> None:
        async def handler(kwargs, call_no):
            if call_no == 1:
                async def step1_stream():
                    yield SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content=None,
                                    tool_calls=[
                                        SimpleNamespace(
                                            index=0,
                                            id="tc_1",
                                            function=SimpleNamespace(name="get_weather", arguments='{"city":'),
                                        )
                                    ],
                                )
                            )
                        ],
                        usage=None,
                    )
                    yield SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content=None,
                                    tool_calls=[
                                        SimpleNamespace(
                                            index=0,
                                            id=None,
                                            function=SimpleNamespace(name="", arguments='"Madrid"}'),
                                        )
                                    ],
                                )
                            )
                        ],
                        usage=SimpleNamespace(
                            prompt_tokens=100,
                            completion_tokens=12,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=80),
                        ),
                    )

                return step1_stream()

            async def step2_stream():
                for piece in ["[动", "作:傲娇", "] ", "马德里", "今天晴朗啦。"]:
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=piece, tool_calls=None))],
                        usage=None,
                    )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=140,
                        completion_tokens=15,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=100),
                    ),
                )

            return step2_stream()

        client = LLMClient(self.cfg, repo=self.repo, primary_client=_FakeAsyncClient(handler))

        async def tool_exec(name: str, args: dict):
            return {"ok": True, "status": "executed", "summary": f"{name}:{args['city']}", "temp": 18}

        events = []
        async for ev in client.stream_with_tools(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "马德里天气"}],
            tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
            tool_executor=tool_exec,
            user_id="owner",
            channel="lingyuan_study",
        ):
            events.append(ev)

        ev_types = [e["event"] for e in events]
        self.assertIn("tool", ev_types)
        self.assertIn("action", ev_types)
        self.assertEqual(ev_types[-1], "done")

        deltas = "".join(e["data"]["text"] for e in events if e["event"] == "delta")
        self.assertEqual(deltas, "马德里今天晴朗啦。")
        self.assertNotIn("动作", deltas)
        self.assertNotIn("傲娇", deltas)

        done_data = events[-1]["data"]
        self.assertEqual(done_data["reply"], "马德里今天晴朗啦。")
        self.assertEqual(done_data["action"], "tsundere")
        self.assertEqual(done_data["usage"]["cached_tokens"], 180)
        self.assertEqual(done_data["tool_trace"][0]["tool"], "get_weather")


if __name__ == "__main__":
    unittest.main()
