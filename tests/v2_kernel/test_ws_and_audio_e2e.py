"""End-to-end tests for WS /v1/ws (auth, ping/pong, zombie cleanup, device RPC) and /v1/audio/*."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from kernel.app import create_app
from kernel.auth import redact_ws_target
from kernel.config import KernelConfig
from kernel.llm.output_parser import parse_structured_output
from kernel.services.audio import AudioForwardService


class _ToolCallingLLM:
    def __init__(self) -> None:
        self.tool_results: list[dict[str, Any]] = []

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
        fallback_emotion_label: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Simulate invoking dynamically registered Layer-2 WS device capability
        assert tool_executor is not None
        tool_res = await tool_executor(
            "invoke_device_action",
            {
                "device_id": "esp32-desk-lamp",
                "capability": "set_brightness",
                "arguments": {"level": 80},
            },
        )
        self.tool_results.append(tool_res)
        clean, action = parse_structured_output(
            f"[动作:开心] 已经把台灯亮度调到 {tool_res.get('result', {}).get('brightness')} 啦~"
        )
        return {
            "reply": clean,
            "action": action.value,
            "tool_trace": [
                {
                    "tool": "invoke_device_action",
                    "status": "ok" if tool_res.get("ok") else "error",
                    "summary": "esp32-desk-lamp.set_brightness",
                }
            ],
            "pending_approvals": [],
            "attachments": [],
            "usage": {"total_tokens": 12},
            "model": "fake-rpc-llm",
        }

    async def complete_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"should_speak": False}


class WsAndAudioE2ETest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "ws_audio_e2e.db"
        self.token = "ws-secret-token"
        self.headers = {"Authorization": f"Bearer {self.token}"}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ws_auth_modes_user_isolation_ping_pong_and_reverse_rpc(self) -> None:
        cfg = KernelConfig(
            core_token=self.token,
            db_path=self.db_path,
            timezone="Europe/Madrid",
            scheduler_enabled=False,
            ws_heartbeat_interval_sec=1.0,
            ws_idle_timeout_sec=3.0,
            ws_auth_timeout_sec=1.0,
            llm_api_key="dummy-key",
        )
        llm = _ToolCallingLLM()
        app = create_app(cfg, llm_client=llm, start_scheduler=False)

        with TestClient(app) as client:
            # 1. Invalid token in ?token= closes with 4401, and log redaction hides token
            self.assertEqual(
                redact_ws_target("/v1/ws?token=super-secret&user_id=owner"),
                "/v1/ws?token=***&user_id=owner",
            )
            with self.assertRaises(WebSocketDisconnect) as ctx:
                with client.websocket_connect("/v1/ws?token=bad-token"):
                    pass
            self.assertEqual(ctx.exception.code, 4401)

            # 2. Header Bearer auth + Guest isolation + First-frame capability registration + RPC
            with (
                client.websocket_connect(
                    "/v1/ws?user_id=guest&channel=web",
                    headers={"Authorization": f"Bearer {self.token}"},
                ) as ws_guest,
                client.websocket_connect("/v1/ws") as ws_owner,
            ):
                guest_auth = ws_guest.receive_json()
                self.assertEqual(guest_auth["type"], "auth_ok")
                self.assertEqual(guest_auth["user_id"], "guest")
                self.assertEqual(guest_auth["auth_mode"], "header")

                # First-frame auth for ESP32 device carrying initial capabilities
                ws_owner.send_json(
                    {
                        "type": "auth",
                        "token": self.token,
                        "user_id": "owner",
                        "channel": "esp32",
                        "device_id": "esp32-desk-lamp",
                        "device_name": "Desk Lamp",
                        "device_type": "iot",
                        "platform": "esp32s3",
                        "capabilities": [
                            {
                                "name": "set_brightness",
                                "description": "Set desk lamp brightness 0-100",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"level": {"type": "integer"}},
                                },
                                "risk": "safe",
                            }
                        ],
                    }
                )
                owner_auth = ws_owner.receive_json()
                self.assertEqual(owner_auth["type"], "auth_ok")
                self.assertEqual(owner_auth["auth_mode"], "first_frame")
                cap_ack = ws_owner.receive_json()
                self.assertEqual(cap_ack["type"], "capabilities_registered")
                self.assertEqual(cap_ack["device_id"], "esp32-desk-lamp")

                # Ping/pong keepalive
                ws_owner.send_json({"type": "ping"})
                pong = ws_owner.receive_json()
                self.assertEqual(pong["type"], "pong")

                # /v1/state lists online device for owner only
                st_owner = client.get("/v1/state?user_id=owner", headers=self.headers).json()
                self.assertEqual(len(st_owner["online_devices"]), 1)
                st_guest = client.get("/v1/state?user_id=guest", headers=self.headers).json()
                self.assertEqual(len(st_guest["online_devices"]), 0)

                # Bus fan-out isolated by user_id
                app.state.runtime.bus.publish(
                    "proactive_message",
                    {"text": "owner only message"},
                    user_id="owner",
                )
                pushed = ws_owner.receive_json()
                self.assertEqual(pushed["type"], "proactive_message")
                self.assertEqual(pushed["payload"]["text"], "owner only message")

                # Bidirectional Layer-2 reverse RPC driven by POST /v1/chat
                chat_holder: dict[str, Any] = {}

                def _call_chat() -> None:
                    chat_holder["resp"] = client.post(
                        "/v1/chat",
                        headers=self.headers,
                        json={
                            "user_id": "owner",
                            "channel": "web",
                            "message": "把台灯调到 80",
                        },
                    )

                worker = threading.Thread(target=_call_chat, daemon=True)
                worker.start()

                invoke_msg = ws_owner.receive_json()
                self.assertEqual(invoke_msg["type"], "device_invoke")
                self.assertEqual(invoke_msg["payload"]["capability"], "set_brightness")
                self.assertEqual(invoke_msg["payload"]["arguments"], {"level": 80})

                ws_owner.send_json(
                    {
                        "type": "invoke_result",
                        "request_id": invoke_msg["payload"]["request_id"],
                        "ok": True,
                        "result": {"brightness": 80},
                    }
                )
                worker.join(timeout=5.0)
                self.assertFalse(worker.is_alive())
                chat_resp = chat_holder["resp"]
                self.assertEqual(chat_resp.status_code, 200)
                self.assertEqual(chat_resp.json()["action"], "happy")
                self.assertIn("80", chat_resp.json()["reply"])
                self.assertEqual(chat_resp.json()["tool_trace"][0]["status"], "ok")

            # After WS closes, dynamic device capability is cleaned up automatically
            time.sleep(0.05)
            st_after = client.get("/v1/state?user_id=owner", headers=self.headers).json()
            self.assertEqual(len(st_after["online_devices"]), 0)

    def test_ws_idle_zombie_cleanup(self) -> None:
        cfg = KernelConfig(
            core_token=self.token,
            db_path=self.db_path,
            timezone="Europe/Madrid",
            scheduler_enabled=False,
            ws_heartbeat_interval_sec=1.0,
            ws_idle_timeout_sec=1.5,
            ws_auth_timeout_sec=1.0,
            llm_api_key="dummy-key",
        )
        app = create_app(cfg, llm_client=_ToolCallingLLM(), start_scheduler=False)

        with TestClient(app) as client:
            # Query ?token= fallback works and zombie connection is closed after idle_timeout
            with client.websocket_connect(
                f"/v1/ws?token={self.token}&user_id=owner&device_id=zombie-node"
            ) as ws:
                auth_ok = ws.receive_json()
                self.assertEqual(auth_ok["auth_mode"], "query")
                # Register capability, then stop responding (never send pong/frames)
                ws.send_json(
                    {
                        "type": "register_capabilities",
                        "device_id": "zombie-node",
                        "capabilities": [{"name": "noop", "description": "noop"}],
                    }
                )
                self.assertEqual(ws.receive_json()["type"], "capabilities_registered")

                # Server emits heartbeat ping after ~1s, then closes with 4408 when idle > 1.5s
                first_ping = ws.receive_json()
                self.assertEqual(first_ping["type"], "ping")
                with self.assertRaises(WebSocketDisconnect) as exc_ctx:
                    while True:
                        ws.receive_json()
                self.assertEqual(exc_ctx.exception.code, 4408)

            time.sleep(0.05)
            st = client.get("/v1/state?user_id=owner", headers=self.headers).json()
            self.assertEqual(len(st["online_devices"]), 0)

    def test_audio_switches_limits_and_cloud_forwarding(self) -> None:
        # 1. Disabled switch -> 503 on both /v1/audio/stt and /v1/audio/tts
        cfg_disabled = KernelConfig(
            core_token=self.token,
            db_path=self.db_path,
            scheduler_enabled=False,
            audio_enabled=False,
        )
        app_disabled = create_app(cfg_disabled, llm_client=_ToolCallingLLM(), start_scheduler=False)
        with TestClient(app_disabled) as client:
            self.assertEqual(
                client.post("/v1/audio/stt", headers=self.headers, content=b"123").status_code,
                503,
            )
            self.assertEqual(
                client.post(
                    "/v1/audio/tts", headers=self.headers, json={"text": "hello"}
                ).status_code,
                503,
            )

        # 2. Enabled but missing upstream key -> 503
        cfg_nokey = KernelConfig(
            core_token=self.token,
            db_path=self.db_path,
            scheduler_enabled=False,
            audio_enabled=True,
            stt_api_key="",
            tts_provider="openai",
            tts_api_key="",
        )
        app_nokey = create_app(cfg_nokey, llm_client=_ToolCallingLLM(), start_scheduler=False)
        with TestClient(app_nokey) as client:
            self.assertEqual(
                client.post(
                    "/v1/audio/stt",
                    headers={**self.headers, "Content-Type": "audio/mpeg"},
                    content=b"fake-audio",
                ).status_code,
                503,
            )
            self.assertEqual(
                client.post(
                    "/v1/audio/tts",
                    headers=self.headers,
                    json={"text": "hello", "format": "mp3"},
                ).status_code,
                503,
            )

        # 3. Enabled with size/length guardrails + mocked httpx forwarding (mp3/opus/wav)
        seen_requests: list[tuple[str, bytes]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen_requests.append((str(request.url), request.content))
            if str(request.url).endswith("/audio/transcriptions"):
                return httpx.Response(200, json={"text": "明天记得交作业"})
            if str(request.url).endswith("/audio/speech"):
                body = json.loads(request.content.decode("utf-8"))
                fmt = body["response_format"]
                return httpx.Response(200, content=f"AUDIO_{fmt}".encode("ascii"))
            return httpx.Response(404)

        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        cfg_ok = KernelConfig(
            core_token=self.token,
            db_path=self.db_path,
            scheduler_enabled=False,
            audio_enabled=True,
            audio_max_upload_bytes=128,
            audio_max_tts_chars=40,
            stt_base_url="https://audio.example/v1",
            stt_api_key="stt-key",
            tts_provider="openai",
            tts_base_url="https://audio.example/v1",
            tts_api_key="tts-key",
        )
        audio_svc = AudioForwardService(cfg_ok, http_client=mock_http)
        app_ok = create_app(
            cfg_ok,
            llm_client=_ToolCallingLLM(),
            audio_service=audio_svc,
            start_scheduler=False,
        )
        with TestClient(app_ok) as client:
            # Oversized upload rejected with 413 before hitting upstream
            big = client.post(
                "/v1/audio/stt",
                headers={**self.headers, "Content-Type": "audio/mpeg"},
                content=b"x" * 200,
            )
            self.assertEqual(big.status_code, 413)

            # Oversized TTS rejected with 413
            long_tts = client.post(
                "/v1/audio/tts",
                headers=self.headers,
                json={"text": "a" * 41, "format": "mp3"},
            )
            self.assertEqual(long_tts.status_code, 413)

            # Multipart STT happy path
            stt_ok = client.post(
                "/v1/audio/stt",
                headers=self.headers,
                files={"file": ("voice.ogg", b"ogg-bytes", "audio/ogg")},
            )
            self.assertEqual(stt_ok.status_code, 200)
            self.assertEqual(stt_ok.json()["text"], "明天记得交作业")

            # TTS mp3 / opus / wav forwarding
            for fmt, expected_mime in (
                ("mp3", "audio/mpeg"),
                ("opus", "audio/opus"),
                ("wav", "audio/wav"),
            ):
                tts_resp = client.post(
                    "/v1/audio/tts",
                    headers=self.headers,
                    json={"text": "早安呀", "format": fmt},
                )
                self.assertEqual(tts_resp.status_code, 200)
                self.assertEqual(tts_resp.headers["content-type"], expected_mime)
                self.assertEqual(tts_resp.content, f"AUDIO_{fmt}".encode("ascii"))

            self.assertEqual(len(seen_requests), 4)


if __name__ == "__main__":
    unittest.main()
