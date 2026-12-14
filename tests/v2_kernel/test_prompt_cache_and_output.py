"""Unit tests for Prompt Cache stability, bucketed history truncation, and output parsing."""

import tempfile
import unittest
from pathlib import Path

from kernel.llm import (
    DynamicContext,
    StreamingActionSanitizer,
    build_chat_messages,
    build_static_system_prompt,
    compute_bucketed_history_limit,
    parse_structured_output,
    slice_bucketed_history,
)
from kernel.schemas import ActionEnum, RiskLevel
from kernel.storage import KernelDatabase, KernelRepository
from kernel.tools import BaseTool, ToolContext, ToolRegistry


class _StubTool(BaseTool):
    def __init__(self, name: str) -> None:
        self.name = name
        self.description = f"Stub tool {name}"
        self.parameters = {"type": "object", "properties": {}, "required": []}
        self.risk = RiskLevel.SAFE

    async def execute(self, args: dict, ctx: ToolContext) -> dict:
        return {"ok": True}


class TestPromptCacheAndOutput(unittest.TestCase):
    def test_static_system_prompt_and_tool_schemas_are_byte_stable(self) -> None:
        persona = {
            "id": "persona_e6ed39b6",
            "name": "零源",
            "system_prompt": "你是零源。",
            "existence_mode": "digital_ai",
        }
        s1 = build_static_system_prompt(persona)
        s2 = build_static_system_prompt(dict(persona))
        self.assertEqual(s1, s2)
        self.assertNotIn("Madrid", s1)
        self.assertNotIn("2026-", s1)

        reg_a = ToolRegistry()
        reg_a.register(_StubTool("z_tool"))
        reg_a.register(_StubTool("a_tool"))
        reg_a.register(_StubTool("m_tool"))

        reg_b = ToolRegistry()
        reg_b.register(_StubTool("m_tool"))
        reg_b.register(_StubTool("z_tool"))
        reg_b.register(_StubTool("a_tool"))

        self.assertEqual(reg_a.export_openai_schemas(), reg_b.export_openai_schemas())
        self.assertEqual(
            [s["function"]["name"] for s in reg_a.export_openai_schemas()],
            ["a_tool", "m_tool", "z_tool"],
        )

    def test_bucketed_history_truncation_keeps_prefix_stable_across_8_turns(self) -> None:
        all_msgs = [
            {
                "id": i + 1,
                "role": "user" if i % 2 == 0 else "assistant",
                "channel": "web",
                "content": f"msg-{i + 1}",
                "created_at": "2026-12-14T10:00:00Z",
                "meta": {},
            }
            for i in range(40)
        ]

        # Turns 20..27 all keep msg-1 as the prefix start
        for n in range(20, 28):
            self.assertEqual(compute_bucketed_history_limit(n, window_target=20, bucket_size=8), n)
            sliced = slice_bucketed_history(all_msgs[:n], window_target=20, bucket_size=8)
            self.assertEqual(sliced[0]["content"], "msg-1")

        # Turn 28 rolls once (drops 8 -> keeps 20, starting at msg-9)
        # Turns 28..35 all share msg-9 as the prefix start!
        for n in range(28, 36):
            sliced = slice_bucketed_history(all_msgs[:n], window_target=20, bucket_size=8)
            self.assertEqual(sliced[0]["content"], "msg-9", f"failed at total={n}")

    def test_dynamic_tail_context_never_pollutes_persisted_chat_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = KernelDatabase(Path(tmp) / "kernel.db")
            repo = KernelRepository(db)
            persona = repo.ensure_default_persona("persona_e6ed39b6")

            repo.add_message(
                user_id="owner",
                persona_id=persona["id"],
                channel="lingyuan_study",
                role="user",
                content="我刚做完一套线性代数",
            )
            history = repo.get_recent_messages("owner", limit=10)
            dyn = DynamicContext(
                time_context="现在 2026-12-14 18:00 周一傍晚",
                emotion_context="【Yui 的内心状态】很开心",
                weather_context="Madrid 晴 14°C",
                online_devices_context="[当前在线设备与动态能力]\n- Jerry PC (pc_jerry): open_app",
                client_context={"pomodoro_done": True, "subject": "Linear Algebra"},
            )
            msgs = build_chat_messages(
                persona,
                history,
                "我今天表现怎么样？",
                dynamic_context=dyn,
            )

            self.assertEqual(msgs[0]["role"], "system")
            self.assertNotIn("线性代数", msgs[0]["content"])
            self.assertNotIn("Madrid", msgs[0]["content"])
            self.assertNotIn("pc_jerry", msgs[0]["content"])

            tail = msgs[-1]["content"]
            self.assertIn("Madrid 晴 14°C", tail)
            self.assertIn("pc_jerry", tail)
            self.assertIn("Linear Algebra", tail)
            self.assertIn("我今天表现怎么样？", tail)

            # Persisted DB must contain zero injected dynamic context
            persisted = repo.get_recent_messages("owner", limit=10)
            self.assertEqual(len(persisted), 1)
            self.assertNotIn("Madrid", persisted[0]["content"])
            self.assertNotIn("pc_jerry", persisted[0]["content"])

    def test_parse_structured_output_strips_action_and_dsml(self) -> None:
        reply, action = parse_structured_output("[动作:开心] 早安呀！<｜DSML｜invoke name=\"x\"></｜DSML｜invoke>")
        self.assertEqual(reply, "早安呀！")
        self.assertEqual(action, ActionEnum.HAPPY)

        reply2, action2 = parse_structured_output("【动作:傲娇】才没有等你呢")
        self.assertEqual(reply2, "才没有等你呢")
        self.assertEqual(action2, ActionEnum.TSUNDERE)

        reply3, action3 = parse_structured_output("嗯，没事。", fallback_emotion_label="犯困迷糊")
        self.assertEqual(reply3, "嗯，没事。")
        self.assertEqual(action3, ActionEnum.SLEEPY)

    def test_streaming_sanitizer_one_char_at_a_time_and_normal_brackets(self) -> None:
        # 1. Leading [动作:开心] streamed 1 char at a time
        san = StreamingActionSanitizer()
        emitted_actions: list[ActionEnum] = []
        emitted_deltas: list[str] = []
        for ch in "[动作:开心] 早安呀！":
            act, delta = san.feed(ch)
            if act is not None:
                emitted_actions.append(act)
            if delta:
                emitted_deltas.append(delta)
        final_reply, final_act = san.finalize()
        self.assertEqual(emitted_actions, [ActionEnum.HAPPY])
        self.assertEqual("".join(emitted_deltas), "早安呀！")
        self.assertEqual(final_reply, "早安呀！")
        self.assertEqual(final_act, ActionEnum.HAPPY)

        # 2. Normal brackets like [注] must NOT be swallowed
        san2 = StreamingActionSanitizer()
        deltas2: list[str] = []
        for ch in "[注] 这里是正常文本":
            _, delta = san2.feed(ch)
            if delta:
                deltas2.append(delta)
        rep2, act2 = san2.finalize()
        self.assertEqual("".join(deltas2), "[注] 这里是正常文本")
        self.assertEqual(rep2, "[注] 这里是正常文本")
        self.assertEqual(act2, ActionEnum.NEUTRAL)

        # 3. Mid-stream action tag + DSML tail must not leak into deltas
        san3 = StreamingActionSanitizer()
        deltas3: list[str] = []
        acts3: list[ActionEnum] = []
        for chunk in ("你好呀", " [动作:害羞]", " 嘿嘿", "<|DSML|invoke name=\"foo\">"):
            act, delta = san3.feed(chunk)
            if act is not None:
                acts3.append(act)
            if delta:
                deltas3.append(delta)
        rep3, act3 = san3.finalize()
        joined = "".join(deltas3)
        self.assertNotIn("动作", joined)
        self.assertNotIn("DSML", joined)
        self.assertEqual(acts3, [ActionEnum.SHY])
        self.assertEqual(rep3, "你好呀 嘿嘿")
        self.assertEqual(act3, ActionEnum.SHY)


if __name__ == "__main__":
    unittest.main()
