"""End-to-end HTTP integration tests for /health and /v1/* routes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi.testclient import TestClient

from kernel.app import create_app
from kernel.config import KernelConfig
from kernel.llm.output_parser import parse_structured_output


class _FakeE2ELLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.reply_text = "[动作:开心] 收到啦，我们继续加油吧~"

    def has_api_key(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        tool_executor: Any = None,
        user_id: str = "owner",
        channel: str = "web",
        source: str = "chat",
        fallback_emotion_label: str = "",
        is_background: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "user_id": user_id,
                "channel": channel,
                "source": source,
                "is_background": is_background,
            }
        )
        clean, action = parse_structured_output(self.reply_text)
        return {
            "reply": clean,
            "action": action.value,
            "tool_trace": [],
            "pending_approvals": [],
            "attachments": [],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            "model": "fake-e2e",
        }

    async def stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        tool_executor: Any = None,
        user_id: str = "owner",
        channel: str = "web",
        source: str = "chat",
        fallback_emotion_label: str = "",
        is_background: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "user_id": user_id,
                "channel": channel,
                "source": source,
                "is_background": is_background,
            }
        )
        clean, action = parse_structured_output(self.reply_text)
        yield {"event": "action", "data": {"action": action.value}}
        for ch in clean:
            yield {"event": "delta", "data": {"text": ch}}
        yield {
            "event": "done",
            "data": {
                "reply": clean,
                "action": action.value,
                "tool_trace": [],
                "pending_approvals": [],
                "attachments": [],
                "usage": {"total_tokens": 25},
            },
        }

    async def complete_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"should_speak": False}


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        ev_name = ""
        ev_data: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                ev_data = json.loads(line[len("data:") :].strip())
        if ev_name:
            events.append((ev_name, ev_data))
    return events


class ApiE2ETest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "kernel_e2e.db"
        self.plugins_dir = Path(__file__).resolve().parents[2] / "plugins"
        self.token = "secret-v2-token"
        self.headers = {"Authorization": f"Bearer {self.token}"}
        self.cfg = KernelConfig(
            core_token=self.token,
            db_path=self.db_path,
            timezone="Europe/Madrid",
            plugins_dir=self.plugins_dir,
            enabled_plugins=("weather", "web_search", "market"),
            scheduler_enabled=False,
            llm_api_key="dummy-key",
        )
        self.llm = _FakeE2ELLM()
        self.app = create_app(self.cfg, llm_client=self.llm, start_scheduler=False)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_auth_health_and_state_persona_hot_update(self) -> None:
        with TestClient(self.app) as client:
            # /health is unauthenticated and reports loaded plugins
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            h_data = health.json()
            self.assertTrue(h_data["ok"])
            self.assertEqual(h_data["plugins_loaded"], ["weather", "web_search", "market"])

            # /v1/* endpoints reject missing/bad token with 401
            for method, path in (
                ("GET", "/v1/state"),
                ("POST", "/v1/chat"),
                ("GET", "/v1/memory"),
                ("GET", "/v1/reminders"),
                ("GET", "/v1/usage"),
                ("GET", "/v1/personas"),
            ):
                resp = client.request(method, path)
                self.assertEqual(resp.status_code, 401, f"Expected 401 on {method} {path}")
                resp_bad = client.request(
                    method, path, headers={"Authorization": "Bearer wrong-token"}
                )
                self.assertEqual(resp_bad.status_code, 401)

            # Persona CRUD + immediate hot-update for persona_e6ed39b6
            personas_resp = client.get("/v1/personas", headers=self.headers)
            self.assertEqual(personas_resp.status_code, 200)
            ids = [p["id"] for p in personas_resp.json()["personas"]]
            self.assertIn("persona_e6ed39b6", ids)

            new_prompt = "你是零源的新版 v2 专属伙伴，温柔且敏锐。"
            patch_p = client.patch(
                "/v1/personas/persona_e6ed39b6",
                headers=self.headers,
                json={"system_prompt": new_prompt, "name": "零源"},
            )
            self.assertEqual(patch_p.status_code, 200)
            self.assertEqual(patch_p.json()["persona"]["system_prompt"], new_prompt)

            # Next /v1/chat immediately picks up updated system_prompt in messages[0]
            chat_resp = client.post(
                "/v1/chat",
                headers=self.headers,
                json={"user_id": "owner", "channel": "lingyuan_study", "message": "你好呀"},
            )
            self.assertEqual(chat_resp.status_code, 200)
            sent_sys = self.llm.calls[-1]["messages"][0]["content"]
            self.assertIn(new_prompt, sent_sys)

            # State read & patch
            st = client.get("/v1/state?user_id=owner", headers=self.headers)
            self.assertEqual(st.status_code, 200)
            self.assertEqual(st.json()["persona"]["name"], "零源")
            st_patch = client.patch(
                "/v1/state",
                headers=self.headers,
                json={"user_id": "owner", "city": "Madrid", "sleep_mode": True},
            )
            self.assertEqual(st_patch.status_code, 200)
            self.assertEqual(st_patch.json()["profile"]["city"], "Madrid")
            self.assertTrue(st_patch.json()["profile"]["sleep_mode"])

    def test_chat_json_sse_cross_channel_sharing_and_user_isolation(self) -> None:
        with TestClient(self.app) as client:
            # Turn 1 on lingyuan_study with transient context
            r1 = client.post(
                "/v1/chat",
                headers=self.headers,
                json={
                    "user_id": "owner",
                    "channel": "lingyuan_study",
                    "message": "我在准备明天的线性代数考试",
                    "context": {"nickname": "小源", "ephemeral_token": "DO_NOT_PERSIST_123"},
                },
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertEqual(d1["action"], "happy")
            self.assertNotIn("[动作:", d1["reply"])
            self.assertIn("DO_NOT_PERSIST_123", self.llm.calls[-1]["messages"][-1]["content"])

            # Turn 2 on discord shares the exact same owner history
            r2 = client.post(
                "/v1/chat",
                headers=self.headers,
                json={"user_id": "owner", "channel": "discord", "message": "刚才聊到哪一门课了？"},
            )
            self.assertEqual(r2.status_code, 200)
            history_msgs = self.llm.calls[-1]["messages"][1:-1]
            self.assertTrue(
                any("线性代数" in str(m.get("content")) for m in history_msgs),
                "Discord channel should share lingyuan_study history for same user_id",
            )

            # Verify transient context NEVER polluted persisted history
            hist_owner = client.get("/v1/history?user_id=owner", headers=self.headers).json()
            self.assertEqual(len(hist_owner["messages"]), 4)
            for m in hist_owner["messages"]:
                self.assertNotIn("DO_NOT_PERSIST_123", m["content"])

            # Separate user_id="guest" is completely isolated
            r_guest = client.post(
                "/v1/chat",
                headers=self.headers,
                json={"user_id": "guest", "channel": "web", "message": "你好"},
            )
            self.assertEqual(r_guest.status_code, 200)
            guest_hist = self.llm.calls[-1]["messages"][1:-1]
            self.assertFalse(any("线性代数" in str(m.get("content")) for m in guest_hist))

            # SSE streaming chat
            self.llm.reply_text = "[动作:害羞] 没问题的，我们一起刷两道题~"
            sse_resp = client.post(
                "/v1/chat",
                headers=self.headers,
                json={"user_id": "owner", "channel": "web", "message": "帮我打气", "stream": True},
            )
            self.assertEqual(sse_resp.status_code, 200)
            self.assertIn("text/event-stream", sse_resp.headers["content-type"])
            parsed = _parse_sse(sse_resp.text)
            ev_names = [e[0] for e in parsed]
            self.assertEqual(ev_names[0], "action")
            self.assertEqual(ev_names[-1], "done")
            self.assertEqual(parsed[-1][1]["action"], "shy")
            self.assertEqual(parsed[-1][1]["reply"], "没问题的，我们一起刷两道题~")

    def test_events_memory_reminders_and_usage_endpoints(self) -> None:
        with TestClient(self.app) as client:
            # Non-desktop event ingestion
            ev_resp = client.post(
                "/v1/events",
                headers=self.headers,
                json={
                    "user_id": "owner",
                    "channel": "lingyuan_study",
                    "device_id": "study-web-1",
                    "event_type": "focus_completed",
                    "payload": {"task_title": "概率论刷题", "duration_minutes": 25},
                },
            )
            self.assertEqual(ev_resp.status_code, 200)
            self.assertEqual(ev_resp.json()["scene"], "study_focus")

            # Memory CRUD + Recall + Isolation
            m_create = client.post(
                "/v1/memory",
                headers=self.headers,
                json={
                    "user_id": "owner",
                    "content": "主人喜欢在学习时喝无糖乌龙茶",
                    "category": "preference",
                    "keywords": ["乌龙茶", "学习"],
                    "importance": 0.9,
                },
            )
            self.assertEqual(m_create.status_code, 200)
            mem_id = m_create.json()["memory"]["id"]

            m_guest = client.get("/v1/memory?user_id=guest", headers=self.headers).json()
            self.assertEqual(len(m_guest["memories"]), 0)

            m_recall = client.post(
                "/v1/memory/recall",
                headers=self.headers,
                json={"user_id": "owner", "query": "乌龙茶"},
            ).json()
            self.assertEqual(len(m_recall["memories"]), 1)

            m_patch = client.patch(
                f"/v1/memory/{mem_id}",
                headers=self.headers,
                json={"user_id": "owner", "status": "pinned"},
            )
            self.assertEqual(m_patch.status_code, 200)
            self.assertEqual(m_patch.json()["memory"]["status"], "pinned")

            m_del = client.delete(f"/v1/memory/{mem_id}?user_id=owner", headers=self.headers)
            self.assertEqual(m_del.status_code, 200)

            # Reminders CRUD + Cancel
            rem_c = client.post(
                "/v1/reminders",
                headers=self.headers,
                json={"user_id": "owner", "title": "提交实验报告", "delay_minutes": 30},
            )
            self.assertEqual(rem_c.status_code, 200)
            rem_id = rem_c.json()["reminder"]["id"]
            self.assertEqual(
                len(client.get("/v1/reminders?user_id=owner", headers=self.headers).json()["reminders"]),
                1,
            )
            self.assertEqual(
                len(client.get("/v1/reminders?user_id=guest", headers=self.headers).json()["reminders"]),
                0,
            )
            rem_cancel = client.post(
                f"/v1/reminders/{rem_id}/cancel?user_id=owner",
                headers=self.headers,
            )
            self.assertEqual(rem_cancel.status_code, 200)
            self.assertEqual(rem_cancel.json()["reminder"]["status"], "cancelled")

            # Usage endpoint
            u_resp = client.get("/v1/usage?scope=day&user_id=owner", headers=self.headers)
            self.assertEqual(u_resp.status_code, 200)
            self.assertIn("background_circuit_breaker", u_resp.json()["usage"])


if __name__ == "__main__":
    unittest.main()
