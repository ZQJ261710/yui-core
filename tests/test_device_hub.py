import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from brain import db, device_hub
from probe_pc import universal_probe


class DeviceHubTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(db, "DB_PATH", directory / "devices.db"))
        self.enterContext(patch.object(device_hub, "_pairing_codes", {}))
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.clock = self.enterContext(patch.object(db, "now_utc", return_value=self.now))
        device_hub.init_devices_db()

    def test_pairing_code_registers_device_and_can_only_be_used_once(self):
        pairing = device_hub.create_pairing_code(ttl_seconds=60, label="Phone setup")
        self.assertRegex(pairing["code"], r"^[A-HJ-NP-Z2-9]{6}$")
        self.assertEqual(pairing["label"], "Phone setup")
        self.assertEqual(pairing["ttl_seconds"], 60)
        self.assertEqual(db.parse_iso_utc(pairing["expires_at"]), self.now + timedelta(seconds=60))
        self.assertNotEqual(device_hub.create_pairing_code()["code"], pairing["code"])

        registration = device_hub.redeem_pairing_code(
            f" {pairing['code'].lower()} ",
            name="Phone", device_type="android_termux", platform="Android", capabilities=["battery"],
        )
        self.assertRegex(registration["device_id"], r"^dev_[0-9a-f]{12}$")
        device = device_hub.verify_device_token(registration["device_token"])
        self.assertEqual(device, registration["device"])
        self.assertEqual(device["device_id"], registration["device_id"])
        self.assertEqual(device["name"], "Phone")
        self.assertEqual(device["device_type"], "android_termux")
        self.assertEqual(device["platform"], "Android")
        self.assertEqual(device["capabilities"], ["battery"])
        with self.assertRaisesRegex(ValueError, "Invalid or expired pairing code"):
            device_hub.redeem_pairing_code(pairing["code"], name="Other phone")
        self.assertEqual(len(device_hub.list_devices()), 1)

    def test_unknown_and_expired_pairing_codes_leave_database_empty(self):
        pairing = device_hub.create_pairing_code(ttl_seconds=30)
        self.clock.return_value = self.now + timedelta(seconds=30)
        for code in ("", "000000", pairing["code"]):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "Invalid or expired pairing code"):
                device_hub.redeem_pairing_code(code, name="Phone")
        self.assertEqual(device_hub.list_devices(), [])

    def test_pairing_can_retry_after_a_database_error(self):
        code = device_hub.create_pairing_code()["code"]
        with patch.object(db, "get_conn", side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertRaises(sqlite3.OperationalError):
                device_hub.redeem_pairing_code(code, name="Phone")

        registration = device_hub.redeem_pairing_code(code, name="Phone")
        self.assertEqual(device_hub.get_device(registration["device_id"])["name"], "Phone")

    def test_master_token_registration_hashes_and_rotates_device_token(self):
        registration = device_hub.register_device_with_master_token(
            name="Laptop", device_id=" laptop ", device_type="linux_pc", platform="Linux",
            capabilities=["battery"],
        )
        token = registration["device_token"]
        self.assertEqual(registration["device_id"], "laptop")
        self.assertRegex(token, r"^yui_dev_[0-9a-f]{32}$")
        self.assertEqual(device_hub.verify_device_token(f" {token} "), registration["device"])
        self.assertIsNone(device_hub.verify_device_token("wrong-token"))
        self.assertIsNone(device_hub.verify_device_token(" "))
        self.assertNotIn("token_hash", registration["device"])
        self.assertNotIn("device_token", registration["device"])
        with closing(db.get_conn()) as conn:
            row = conn.execute("SELECT token_hash FROM devices WHERE device_id = ?", ("laptop",)).fetchone()
        self.assertEqual(row["token_hash"], device_hub.hash_token(token))
        self.assertNotEqual(row["token_hash"], token)

        self.clock.return_value = self.now + timedelta(seconds=10)
        rotated = device_hub.register_device_with_master_token(
            name="Renamed laptop", device_id="laptop", device_type="linux_pc", platform="Linux",
        )
        self.assertNotEqual(rotated["device_token"], token)
        self.assertIsNone(device_hub.verify_device_token(token))
        self.assertEqual(device_hub.verify_device_token(rotated["device_token"]), rotated["device"])
        self.assertEqual(rotated["device"]["name"], "Renamed laptop")
        self.assertEqual(rotated["device"]["capabilities"], ["battery"])
        self.assertEqual(rotated["device"]["created_at"], registration["device"]["created_at"])
        self.assertEqual(rotated["device"]["last_seen"], db.to_iso_utc(self.clock.return_value))
        self.assertEqual(len(device_hub.list_devices()), 1)

    def test_revoke_marks_device_offline_and_delete_removes_it(self):
        registration = device_hub.register_device_with_master_token(name="Phone", device_id="phone")
        self.assertFalse(device_hub.revoke_device("missing"))
        self.assertTrue(device_hub.revoke_device("phone"))
        self.assertIsNone(device_hub.verify_device_token(registration["device_token"]))
        [device] = device_hub.list_devices()
        self.assertIs(device["revoked"], True)
        self.assertIs(device["online"], False)
        self.assertEqual(device["seconds_ago"], 0)
        self.assertTrue(device_hub.delete_device("phone"))
        self.assertFalse(device_hub.delete_device("phone"))
        self.assertIsNone(device_hub.get_device("phone"))
        self.assertEqual(device_hub.list_devices(), [])

    def test_heartbeat_inserts_then_updates_status_and_preserves_omitted_details(self):
        first = device_hub.upsert_device_heartbeat(
            "laptop", name="Laptop", device_type="linux_pc", platform="Linux", current_app="Editor",
            window_title="notes.txt", battery_pct=75, charging=True, network="Wi-Fi",
            location_hint="Office", capabilities=["foreground"], meta={"idle_seconds": 0},
        )
        self.assertEqual(first["current_app"], "Editor")
        self.assertEqual(first["window_title"], "notes.txt")
        self.assertEqual(first["battery_pct"], 75)
        self.assertIs(first["charging"], True)
        self.assertEqual(first["network"], "Wi-Fi")
        self.assertEqual(first["location_hint"], "Office")
        self.assertEqual(first["last_seen"], db.to_iso_utc(self.now))

        self.clock.return_value = self.now + timedelta(seconds=5)
        updated = device_hub.upsert_device_heartbeat(
            "laptop", status="idle", battery_pct=0, charging=False,
        )
        for key in ("name", "device_type", "platform", "capabilities", "meta", "created_at"):
            with self.subTest(key=key):
                self.assertEqual(updated[key], first[key])
        self.assertEqual(updated["status"], "idle")
        self.assertEqual(updated["current_app"], "")
        self.assertEqual(updated["battery_pct"], 0)
        self.assertIs(updated["charging"], False)
        self.assertEqual(updated["last_seen"], db.to_iso_utc(self.clock.return_value))
        self.assertEqual(device_hub.get_device("laptop"), updated)
        self.assertEqual(len(device_hub.list_devices()), 1)

    def test_online_window_includes_boundary_and_orders_by_last_seen(self):
        device_hub.upsert_device_heartbeat("older")
        self.clock.return_value = self.now + timedelta(seconds=1)
        device_hub.upsert_device_heartbeat("newer")
        self.clock.return_value = self.now + timedelta(seconds=91)

        devices = device_hub.list_devices()
        self.assertEqual(
            [(device["device_id"], device["seconds_ago"], device["online"]) for device in devices],
            [("newer", 90, True), ("older", 91, False)],
        )
        self.assertTrue(all(device["online"] for device in device_hub.list_devices(91)))
        self.assertFalse(any(device["online"] for device in device_hub.list_devices(89)))

    def test_active_summary_includes_low_battery_and_recently_offline_devices(self):
        self.assertEqual(device_hub.get_active_device_summary(), "")
        self.clock.return_value = self.now - timedelta(hours=2)
        device_hub.upsert_device_heartbeat("stale", name="Stale tablet")
        self.clock.return_value = self.now - timedelta(seconds=181)
        device_hub.upsert_device_heartbeat("tablet", name="Tablet", device_type="mobile_web")
        self.clock.return_value = self.now - timedelta(seconds=1)
        device_hub.upsert_device_heartbeat("dock", name="Dock", battery_pct=21)
        self.clock.return_value = self.now
        device_hub.upsert_device_heartbeat(
            "laptop", name="Laptop", device_type="linux_pc", current_app="Editor",
            location_hint="Office", battery_pct=20, charging=True,
        )
        device_hub.upsert_device_heartbeat("revoked", name="Revoked phone")
        device_hub.revoke_device("revoked")

        online, offline = device_hub.get_active_device_summary().splitlines()
        self.assertIn("Laptop（linux_pc）", online)
        self.assertIn("正在使用 Editor", online)
        self.assertIn("位置 Office", online)
        self.assertIn("电量 20%(充电中)，低电量", online)
        self.assertIn("电量 21%", online)
        self.assertEqual(online.count("低电量"), 1)
        self.assertEqual(offline, "最近离线：Tablet（mobile_web）")
        self.assertNotIn("Revoked phone", online)
        self.assertNotIn("Stale tablet", online)


class DeviceNetworkTests(unittest.TestCase):
    def test_is_loopback_host(self):
        for host in (None, "", " LOCALHOST ", "testclient", "127.0.0.2", "::1", "::ffff:127.0.0.1"):
            with self.subTest(host=host):
                self.assertTrue(device_hub.is_loopback_host(host))
        for host in ("0.0.0.0", "::", "::ffff:192.168.1.1", "100.64.0.2", "example.test", "127.0.0.1:8000"):
            with self.subTest(host=host):
                self.assertFalse(device_hub.is_loopback_host(host))

    def test_discover_lan_urls_classifies_and_deduplicates_addresses(self):
        addresses = ["100.64.0.2", "10.0.0.2", "172.31.0.2", "192.168.1.2", "192.168.1.2", "8.8.8.8"]
        with (
            patch.object(device_hub.socket, "gethostname", return_value="device"),
            patch.object(device_hub.socket, "gethostbyname_ex", return_value=("device", [], addresses)),
            patch.object(device_hub.socket, "socket") as socket_factory,
        ):
            socket_factory.return_value.__enter__.return_value.getsockname.return_value = ("10.0.0.3", 50000)
            urls = device_hub.discover_lan_urls(port=8123)

        self.assertEqual(
            [(entry["kind"], entry["ip"], entry["label"]) for entry in urls],
            [
                ("tailscale", "100.64.0.2", "Tailscale"),
                ("lan", "10.0.0.2", "局域网"),
                ("lan", "10.0.0.3", "局域网"),
                ("lan", "172.31.0.2", "局域网"),
                ("lan", "192.168.1.2", "局域网"),
                ("local", "127.0.0.1", "本机"),
            ],
        )
        for entry in urls:
            self.assertEqual(entry["url"], f"http://{entry['ip']}:8123")

    def test_discover_lan_urls_keeps_loopback_when_lookups_fail(self):
        with (
            patch.object(device_hub.socket, "gethostbyname_ex", side_effect=OSError),
            patch.object(device_hub.socket, "socket", side_effect=OSError),
        ):
            self.assertEqual(device_hub.discover_lan_urls(), [
                {"kind": "local", "ip": "127.0.0.1", "label": "本机", "url": "http://127.0.0.1:8000"},
            ])


class UniversalProbeTests(unittest.TestCase):
    def test_parse_macos_pmset_output(self):
        for output, expected in (
            ("Now drawing from 'AC Power'\n -InternalBattery-0 84%; charging; 0:40 remaining", (84, True)),
            ("-InternalBattery-0 0%; discharging; 0:00 remaining", (0, False)),
            ("-InternalBattery-0 100%; charged; 0:00 remaining", (100, False)),
            ("-InternalBattery-0 101%; unknown;", (None, None)),
            ("Now drawing from 'AC Power'", (None, None)),
        ):
            with self.subTest(output=output):
                self.assertEqual(universal_probe.parse_macos_pmset_output(output), expected)

    def test_parse_termux_battery_json(self):
        for output, expected in (
            ('{"percentage": 32, "status": "CHARGING"}', (32, True)),
            ({"percentage": "100", "status": "NOT_CHARGING"}, (100, False)),
            ({"percentage": -1, "status": "discharging"}, (None, False)),
            ({"percentage": 40, "status": "unknown"}, (40, None)),
            ("[]", (None, None)),
            ("invalid JSON", (None, None)),
        ):
            with self.subTest(output=output):
                self.assertEqual(universal_probe.parse_termux_battery_json(output), expected)

    def test_parse_linux_power_supply(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mains = root / "AC"
            mains.mkdir()
            (mains / "type").write_text("Mains\n", encoding="utf-8")
            self.assertEqual(universal_probe.parse_linux_power_supply(root), (None, None))

            battery = root / "BAT0"
            battery.mkdir()
            (battery / "type").write_text("Battery\n", encoding="utf-8")
            (battery / "capacity").write_text("67\n", encoding="utf-8")
            (battery / "status").write_text("Charging\n", encoding="utf-8")
            self.assertEqual(universal_probe.parse_linux_power_supply(root), (67, True))
            self.assertEqual(universal_probe.parse_linux_power_supply(battery), (67, True))

            (battery / "capacity").write_text("unknown\n", encoding="utf-8")
            (battery / "status").write_text("Discharging\n", encoding="utf-8")
            self.assertEqual(universal_probe.parse_linux_power_supply(root), (None, False))
            self.assertEqual(universal_probe.parse_linux_power_supply(root / "missing"), (None, None))

    def test_pair_once_saves_credentials_used_by_next_once_heartbeat(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config_path = directory / "probe" / "device.json"
        server = "http://yui.test:8000"
        config_args = ["--config", str(config_path), "--once"]
        status = {
            "platform": "Linux", "status": "active", "current_app": "Editor", "window_title": "notes.txt",
            "battery_pct": 19, "charging": False, "network": "", "meta": {},
        }
        with (
            patch.object(universal_probe, "detect_platform", return_value=("Linux", "linux_pc")),
            patch.object(universal_probe, "collect_status", return_value=status) as collect_status,
            patch.object(universal_probe.requests, "post") as post,
            redirect_stdout(io.StringIO()),
        ):
            response = post.return_value
            response.json.return_value = {"device_id": "dev_test", "device_token": "test-token"}
            self.assertEqual(universal_probe.main([
                *config_args, "--server", f"{server}/", "--pair", "ABC234", "--name", "Laptop",
                "--device-type", "custom_pc",
            ]), 0)
            post.assert_called_once_with(
                f"{server}/api/sync/pair",
                json={"code": "ABC234", "name": "Laptop", "device_type": "custom_pc", "platform": "Linux"},
                timeout=universal_probe.REQUEST_TIMEOUT,
            )
            response.raise_for_status.assert_called_once_with()
            collect_status.assert_not_called()
            self.assertEqual(universal_probe.load_config(config_path), {
                "server": server, "device_id": "dev_test", "device_token": "test-token",
                "name": "Laptop", "device_type": "custom_pc",
            })

            post.reset_mock()
            self.assertEqual(universal_probe.main(config_args), 0)
            collect_status.assert_called_once_with("Linux")
            post.assert_called_once_with(
                f"{server}/api/devices/heartbeat",
                json={"device_id": "dev_test", "name": "Laptop", "device_type": "custom_pc", **status},
                headers={"Authorization": "Bearer test-token"},
                timeout=universal_probe.REQUEST_TIMEOUT,
            )
            response.raise_for_status.assert_called_once_with()

    def test_once_returns_failure_for_http_error_with_explicit_token(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config_path = directory / "device.json"
        server = "http://yui.test"
        universal_probe.save_config(config_path, {
            "server": server, "device_id": "dev_saved", "device_token": "saved-token", "name": "Laptop",
        })
        status = {"platform": "Linux", "status": "active"}
        stderr = io.StringIO()
        with (
            patch.object(universal_probe, "detect_platform", return_value=("Linux", "linux_pc")),
            patch.object(universal_probe, "collect_status", return_value=status),
            patch.object(universal_probe.requests, "post") as post,
            redirect_stderr(stderr),
        ):
            post.return_value.raise_for_status.side_effect = universal_probe.requests.HTTPError("401 Unauthorized")
            self.assertEqual(universal_probe.main([
                "--config", str(config_path), "--token", "override-token", "--once",
            ]), 1)

        post.assert_called_once_with(
            f"{server}/api/devices/heartbeat",
            json={"name": "Laptop", "device_type": "linux_pc", **status},
            headers={"Authorization": "Bearer override-token"},
            timeout=universal_probe.REQUEST_TIMEOUT,
        )
        self.assertIn("Heartbeat failed: 401 Unauthorized", stderr.getvalue())

    def test_pair_once_rejects_missing_credentials_without_saving_config(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config_path = directory / "device.json"
        stderr = io.StringIO()
        with (
            patch.object(universal_probe, "detect_platform", return_value=("Linux", "linux_pc")),
            patch.object(universal_probe.requests, "post") as post,
            redirect_stderr(stderr),
        ):
            post.return_value.json.return_value = {"device_id": "dev_test"}
            self.assertEqual(universal_probe.main([
                "--config", str(config_path), "--server", "http://yui.test", "--pair", "ABC234",
                "--name", "Laptop", "--once",
            ]), 1)

        post.assert_called_once()
        self.assertFalse(config_path.exists())
        self.assertIn("Pairing response did not contain device credentials", stderr.getvalue())
