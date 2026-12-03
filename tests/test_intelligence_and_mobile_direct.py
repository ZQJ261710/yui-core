import gc
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from brain import chat_store, companion_fx, db, device_hub, llm, main, memory_engine, webui_api, webui_store


MASTER_TOKEN = "yui_master_test_mobile_direct"
PROXY_HEADERS = {"cf-connecting-ip": "203.0.113.9"}


class IntelligenceAndMobileDirectTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(gc.collect)
        self.enterContext(patch.object(db, "DB_PATH", self.root / "yui.db"))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", self.root / "chat.db"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=self.root / "config.json", ENV_PATH=self.root / ".env",
        ))
        self.enterContext(patch.object(device_hub, "_subscribers", set()))
        self.enterContext(patch.object(main.process_manager, "add_log"))
        webui_store.CONFIG_PATH.write_text(json.dumps({
            "sync": {"enabled": False, "master_token": "", "port": 8123},
            "life": {"enabled": False},
            "weather": {"enabled": False},
            "memory": {"enabled": True},
            "companion_fx": {"stickers_enabled": True},
        }), encoding="utf-8")
        db.init_db()
        device_hub.init_devices_db()
        # Skip the service and scheduler lifespan, using isolated storage instead.
        self.local = TestClient(main.app, client=("127.0.0.1", 12345))
        self.remote = TestClient(main.app, client=("203.0.113.10", 12345))
        self.addCleanup(self.local.close)
        self.addCleanup(self.remote.close)

    def test_tunnel_lifecycle_enables_sync_and_returns_direct_links(self):
        public_url = "https://mobile-direct.trycloudflare.com"
        stopped = {"running": False, "status": "stopped", "magic_url": "", "shortcut_ping_url": ""}

        def running(*, token):
            return {
                "running": True, "status": "running", "public_url": public_url,
                "cloudflared_available": True, "error": "",
                "magic_url": f"{public_url}/m?t={token}",
                "shortcut_ping_url": f"{public_url}/api/ping?t={token}&device=Phone&status=active",
            }

        with patch.object(webui_api, "tunnel_manager", autospec=True) as tunnel:
            tunnel.start.side_effect = lambda *, port, token: running(token=token)
            tunnel.get_status.side_effect = running
            tunnel.stop.return_value = stopped

            start = self.local.post("/api/sync/tunnel/start")
            self.assertEqual(start.status_code, 200, start.text)
            sync = webui_store.get_sync_config()
            self.assertIs(sync["enabled"], True)
            token = sync["master_token"]
            self.assertTrue(token)
            tunnel.start.assert_called_once_with(port=8123, token=token)
            self.assertEqual(start.json(), {"ok": True, **running(token=token)})

            restarted = self.local.post("/api/sync/tunnel/start")
            self.assertEqual(restarted.status_code, 200, restarted.text)
            self.assertEqual(restarted.json(), start.json())
            self.assertEqual(tunnel.start.call_count, 2)
            tunnel.start.assert_called_with(port=8123, token=token)
            self.assertEqual(webui_store.get_sync_config()["master_token"], token)

            status = self.local.get("/api/sync/tunnel/status")
            self.assertEqual(status.status_code, 200, status.text)
            self.assertEqual(status.json(), running(token=token))
            tunnel.get_status.assert_called_once_with(token=token)

            stop = self.local.post("/api/sync/tunnel/stop")
            self.assertEqual(stop.status_code, 200, stop.text)
            self.assertEqual(stop.json(), {"ok": True, **stopped})
            tunnel.stop.assert_called_once_with()

    def test_ping_get_accepts_short_token_from_remote_and_tunnel(self):
        cfg = webui_store.load_config()
        cfg["sync"].update(enabled=True, master_token=MASTER_TOKEN)
        webui_store.save_config(cfg, sync_env=False)
        params = {"device": "iPhone", "battery": "82", "charging": "1", "app": "Bilibili", "place": "外面"}
        expected = {
            "name": "iPhone", "device_type": "mobile_shortcut", "status": "active",
            "battery_pct": 82, "charging": True, "current_app": "Bilibili", "location_hint": "外面",
        }
        denied = self.local.get("/api/ping", params=params, headers=PROXY_HEADERS)
        self.assertEqual(denied.status_code, 401, denied.text)
        self.assertEqual(device_hub.list_devices(), [])
        for transport, client, headers in (
            ("remote", self.remote, {}), ("cloudflare", self.local, PROXY_HEADERS),
        ):
            with self.subTest(transport=transport):
                result = client.get("/api/ping", params={**params, "t": MASTER_TOKEN}, headers=headers)
                self.assertEqual(result.status_code, 200, result.text)
                body = result.json()
                self.assertIs(body["ok"], True)
                device = body["device"]
                self.assertEqual({key: device[key] for key in expected}, expected)
                self.assertIs(device["charging"], True)
                self.assertEqual(device_hub.get_device(device["device_id"]), device)
        self.assertEqual(len(device_hub.list_devices()), 1)

    def test_discord_chat_recalls_core_memories_without_attaching_builtin_svg(self):
        with patch.object(companion_fx, "_last_sticker_at", None):
            sticker = companion_fx.maybe_pick_sticker("happy", force=True, base_dir=self.root / "stickers")
        self.assertIsNotNone(sticker)
        self.assertEqual(sticker["url"], "/api/stickers/builtin/happy.svg")
        with (
            patch.object(companion_fx, "maybe_pick_sticker", return_value=sticker) as pick_sticker,
            patch.object(main.proactive_engine, "on_user_message"),
            patch.object(memory_engine, "recall_memories", return_value=[]) as recall,
            patch.object(memory_engine, "maybe_schedule_extraction"),
            patch.object(llm, "generate_chat_reply_with_tools", return_value={"reply": "Hello! [动作:happy]"}),
        ):
            result = self.local.post("/chat", json={"message": "Hello", "source": "discord"})
        self.assertEqual(result.status_code, 200, result.text)
        body = result.json()
        self.assertEqual(body["action"], "happy")
        self.assertEqual(body["attachments"], [])
        self.assertNotIn("attachments", body["assistant_message"]["meta"])
        pick_sticker.assert_called_once()
        recall.assert_called_once()
        self.assertIs(recall.call_args.kwargs["include_core"], True)

    def test_aux_model_override_and_blank_fallback_preserve_primary_settings(self):
        primary = ("test-key", "https://llm.example.test/v1", "primary-model")
        cfg = webui_store.load_config()
        cfg["llm"].update(zip(("api_key", "base_url", "model"), primary), aux_model=" ")
        webui_store.save_config(cfg, sync_env=False)
        main_client, aux_client = object(), object()
        with (
            patch.multiple(llm, _client=None, _client_sig=None, _aux_client=None, _aux_client_sig=None),
            patch.object(llm, "OpenAI", side_effect=[main_client, aux_client]) as factory,
        ):
            self.assertEqual(llm._get_llm_settings(), primary)
            self.assertIs(llm._get_client(), main_client)
            self.assertEqual(llm._get_aux_client_and_model(), (main_client, primary[2]))
            factory.assert_called_once()

            cfg["llm"]["aux_model"] = "auxiliary-model"
            webui_store.save_config(cfg, sync_env=False)
            self.assertEqual(llm._get_aux_client_and_model(), (aux_client, "auxiliary-model"))
            self.assertEqual(llm._get_llm_settings(), primary)
