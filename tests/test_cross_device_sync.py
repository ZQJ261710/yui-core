import gc
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import DEFAULT, patch

from fastapi.testclient import TestClient

from brain import chat_store, db, device_hub, main, reminder_engine, token_tracker, webui_store


MASTER_TOKEN = "yui_master_test_sync"
REMOTE_ADDRESS = ("203.0.113.10", 12345)


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


class CrossDeviceSyncTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(gc.collect)  # Release SQLite handles before Windows removes the files.
        self.enterContext(patch.object(db, "DB_PATH", root / "yui.db"))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", root / "chat.db"))
        self.enterContext(patch.object(reminder_engine, "REMINDER_DB_PATH", root / "reminders.db"))
        self.enterContext(patch.object(token_tracker, "USAGE_DIR", root / "token_usage"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=root / "config.json", ENV_PATH=root / ".env",
        ))
        self.enterContext(patch.multiple(device_hub, _pairing_codes={}, _subscribers=set()))
        self.enterContext(patch.object(device_hub, "discover_lan_urls", return_value=[]))
        self.enterContext(patch.multiple(main.process_manager, status_all=DEFAULT, add_log=DEFAULT))
        main.process_manager.status_all.return_value = {}
        webui_store.CONFIG_PATH.write_text(json.dumps({
            "sync": {"enabled": False, "master_token": ""},
            "life": {"enabled": False}, "memory": {"enabled": False},
            "weather": {"enabled": False}, "companion_fx": {"stickers_enabled": False},
        }), encoding="utf-8")

        # Initialize storage directly so TestClient can skip the service and scheduler lifespan.
        db.init_db()
        chat_store.init_chat_db()
        device_hub.init_devices_db()
        main.pc_agent.init_agent_db()
        self.local = TestClient(main.app, client=("127.0.0.1", 12345))
        self.remote = TestClient(main.app, client=REMOTE_ADDRESS)
        self.addCleanup(self.local.close)
        self.addCleanup(self.remote.close)

    def enable_sync(self):
        config = webui_store.load_config()
        config["sync"].update(enabled=True, master_token=MASTER_TOKEN, allow_remote_pc_tools=False)
        webui_store.save_config(config, sync_env=False)

    def test_loopback_and_remote_public_routes_when_sync_is_disabled(self):
        self.assertEqual(self.local.get("/api/status").status_code, 200)
        info = self.local.get("/api/sync/info")
        self.assertEqual(info.status_code, 200, info.text)
        self.assertIs(info.json()["sync"]["enabled"], False)

        for path in ("/m", "/manifest.json", "/sw.js", "/health", "/api/sync/auth/status"):
            with self.subTest(path=path):
                self.assertEqual(self.remote.get(path, follow_redirects=False).status_code, 200)

    def test_remote_status_requires_enabled_sync_and_token(self):
        self.assertEqual(self.remote.get("/api/status").status_code, 403)
        self.enable_sync()
        self.assertEqual(self.remote.get("/api/status").status_code, 401)

    def test_pairing_code_grants_cookie_and_bearer_access_until_revoked(self):
        self.enable_sync()
        issued = self.local.post("/api/sync/pairing-code", json={"ttl_seconds": 60})
        self.assertEqual(issued.status_code, 200, issued.text)
        code = issued.json()["code"]
        self.assertTrue(code)

        paired = self.remote.post("/api/sync/pair", json={"code": code, "name": "Phone"})
        self.assertEqual(paired.status_code, 200, paired.text)
        device_id, token = paired.json()["device_id"], paired.json()["device_token"]
        self.assertTrue(token)
        self.assertEqual(paired.cookies.get("yui_sync_token"), token)

        # The second client has an empty cookie jar, so its requests exercise Bearer auth alone.
        header_client = TestClient(main.app, client=REMOTE_ADDRESS)
        self.addCleanup(header_client.close)
        heartbeat = "/api/devices/heartbeat"
        for mode, client, headers, payload in (
            ("cookie", self.remote, {}, {}),
            ("device bearer", header_client, bearer(token), {}),
            ("master bearer", header_client, bearer(MASTER_TOKEN), {"device_id": device_id}),
        ):
            with self.subTest(mode=mode):
                self.assertEqual(client.get("/api/status", headers=headers).status_code, 200)
                response = client.post(heartbeat, headers=headers, json=payload)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["device"]["device_id"], device_id)

        revoked = header_client.post(f"/api/devices/{device_id}/revoke", headers=bearer(MASTER_TOKEN))
        self.assertEqual(revoked.status_code, 200, revoked.text)
        self.assertEqual(header_client.get("/api/status", headers=bearer(token)).status_code, 401)
        self.assertEqual(self.remote.get("/api/status").status_code, 401)

    def test_remote_chat_disables_pc_tools(self):
        self.enable_sync()
        with (
            patch.object(main.proactive_engine, "on_user_message"),
            patch.object(main.llm, "generate_chat_reply_with_tools", return_value={"reply": "Hello"}) as generate,
        ):
            response = self.remote.post("/chat", json={"message": "Hi"}, headers=bearer(MASTER_TOKEN))

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["reply"], "Hello")
        generate.assert_called_once()
        self.assertIs(generate.call_args.kwargs["allow_pc_tools"], False)
        self.assertIsNone(generate.call_args.kwargs["tools"])

    def test_snapshot_import_exports_saved_chat_and_deduplicates_reimports(self):
        self.enable_sync()
        message = {
            "role": "user", "content": "Hello from my phone", "source": "mobile",
            "created_at": "2026-01-01T12:00:00+00:00", "meta": {"device_name": "Phone"},
        }
        path = "/api/sync/snapshot"
        headers = bearer(MASTER_TOKEN)
        payload = {"version": 1, "messages": [message], "memories": []}
        for expected in (1, 0):
            with self.subTest(expected=expected):
                response = self.remote.post(f"{path}/import", json=payload, headers=headers)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["imported"], {"messages": expected, "memories": 0})

        exported = self.remote.get(path, headers=headers)
        self.assertEqual(exported.status_code, 200, exported.text)
        snapshot = exported.json()
        self.assertEqual(snapshot["version"], 1)
        self.assertEqual(snapshot["memories"], [])
        [saved] = snapshot["messages"]
        self.assertEqual({key: saved[key] for key in message}, message)

    def test_config_persists_sync_changes_and_enables_master_token_access(self):
        updates = {
            "enabled": True, "port": 8123, "allow_remote_pc_tools": True,
            "public_url": "https://yui.example.test",
        }
        with patch.dict(os.environ):
            response = self.local.put("/api/config", json={"sync": updates})
        self.assertEqual(response.status_code, 200, response.text)
        sync = response.json()["config"]["sync"]
        self.assertEqual({key: sync[key] for key in updates}, updates)
        self.assertTrue(sync["master_token"])
        self.assertEqual(webui_store.get_sync_config(), sync)

        info = self.remote.get("/api/sync/info", headers=bearer(sync["master_token"]))
        self.assertEqual(info.status_code, 200, info.text)
        self.assertEqual(info.json()["sync"], sync)
        self.assertEqual(info.json()["primary_url"], updates["public_url"])
