import unittest
from unittest.mock import Mock, call, patch

import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import webui_api
from probe_pc import dsh_pet_bridge


class BridgeMessageTests(unittest.TestCase):
    def test_should_forward_supported_assistant_messages(self):
        for source in ("proactive", "reminder", "live2d"):
            with self.subTest(source=source):
                message = {"source": source, "role": "assistant", "content": "早上好"}
                self.assertTrue(dsh_pet_bridge.should_forward_message(message))
                self.assertFalse(dsh_pet_bridge.should_forward_message({**message, "role": "user"}))

    def test_should_filter_empty_and_unsupported_messages(self):
        message = {"source": "proactive", "role": "assistant", "content": "早上好"}
        for content in ("", " \n\t", None):
            with self.subTest(content=content):
                self.assertFalse(dsh_pet_bridge.should_forward_message({**message, "content": content}))
        self.assertFalse(dsh_pet_bridge.should_forward_message({**message, "source": "unknown"}))

    def test_resolve_animation(self):
        for message, current_emotion, expected in (
            ({"source": "reminder", "meta": {"action": " Tsundere "}}, "很开心", "aojiao"),
            ({"source": "reminder"}, "很开心", "tixing"),
            ({"meta": {"reminder_id": 42}}, "很开心", "tixing"),
            ({"meta": {"emotion_label": "犯困迷糊"}}, "很开心", "dakeshui"),
            ({"meta": {"action": "unknown"}}, "很开心", "kaixin"),
            ({}, "平静", ""),
        ):
            with self.subTest(message=message, current_emotion=current_emotion):
                self.assertEqual(dsh_pet_bridge.resolve_animation(message, current_emotion), expected)


def mock_response(payload=None, status_code=200):
    response = Mock(spec=requests.Response)
    response.status_code = status_code
    response.json.return_value = payload
    return response


class DshPetClientTests(unittest.TestCase):
    def setUp(self):
        self.client = dsh_pet_bridge.DshPetClient(pet="Yui", timeout=2.0)
        self.post = self.enterContext(patch.object(dsh_pet_bridge.requests, "post"))
        self.message = {
            "role": "assistant",
            "source": "live2d",
            "content": "[动作:开心] 早上好",
            "meta": {"action": "happy"},
        }
        base_url = "http://127.0.0.1:7340/dsh-pet-7340"
        self.lock_call = call(
            f"{base_url}/lock", params={"pet": "Yui"}, json={"ttlMs": 12000}, timeout=2.0,
        )
        self.broadcast_call = call(
            f"{base_url}/broadcast",
            params={"lock": "lock-1", "pet": "Yui"},
            json={"text": "早上好", "animation": "kaixin", "durationMs": 4500},
            timeout=2.0,
        )
        self.release_call = call(
            f"{base_url}/lock/release", params={"pet": "Yui"}, json={"lockId": "lock-1"}, timeout=2.0,
        )

    def test_deliver_message_acquires_lock_broadcasts_and_releases(self):
        self.post.side_effect = [
            mock_response({"lockId": "lock-1"}),
            mock_response({"ok": True}),
            mock_response(status_code=204),
        ]

        self.assertIs(self.client.deliver_message(self.message), True)
        self.assertEqual(self.post.call_args_list, [self.lock_call, self.broadcast_call, self.release_call])

    def test_deliver_message_returns_false_and_releases_on_lock_lost(self):
        self.post.side_effect = [
            mock_response({"lockId": "lock-1"}),
            mock_response({"status": "lock-lost"}),
            mock_response(status_code=204),
        ]

        self.assertIs(self.client.deliver_message(self.message), False)
        self.assertEqual(self.post.call_args_list, [self.lock_call, self.broadcast_call, self.release_call])

    def test_deliver_message_returns_false_when_offline_before_lock(self):
        self.post.side_effect = requests.ConnectionError("dsh-pet offline")

        self.assertIs(self.client.deliver_message(self.message), False)
        self.assertEqual(self.post.call_args_list, [self.lock_call])

    def test_deliver_message_attempts_release_when_connection_drops_after_lock(self):
        self.post.side_effect = [
            mock_response({"lockId": "lock-1"}),
            requests.ConnectionError("connection lost during broadcast"),
            requests.ConnectionError("connection still offline during release"),
        ]

        self.assertIs(self.client.deliver_message(self.message), False)
        self.assertEqual(self.post.call_args_list, [self.lock_call, self.broadcast_call, self.release_call])


class DshPetServiceRouteTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(webui_api.router)
        self.client = self.enterContext(TestClient(app))

    def test_dsh_pet_service_actions(self):
        for action in ("start", "stop", "restart"):
            with (
                self.subTest(action=action),
                patch.object(webui_api.process_manager, action, return_value={"key": "dsh_pet"}) as operate,
            ):
                response = self.client.post(f"/api/services/dsh_pet/{action}")

                self.assertEqual(response.status_code, 200, response.text)
                operate.assert_called_once_with("dsh_pet")

    def test_unknown_service_returns_not_found(self):
        with patch.object(webui_api.process_manager, "start") as start:
            response = self.client.post("/api/services/unknown_service/start")

        self.assertEqual(response.status_code, 404, response.text)
        start.assert_not_called()
