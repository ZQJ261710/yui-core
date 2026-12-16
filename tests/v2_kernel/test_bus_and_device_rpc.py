"""Async tests for EventBus user isolation and Layer-2 dynamic device capability RPC."""

import asyncio
import unittest

from kernel.bus import EventBus


class TestBusAndDeviceRPC(unittest.IsolatedAsyncioTestCase):
    async def test_event_bus_user_isolation_and_topic_filter(self) -> None:
        bus = EventBus(queue_maxsize=4)
        c_owner = bus.connect_ws("owner", channel="lingyuan_study", topics=["proactive", "reminder"])
        c_alice = bus.connect_ws("alice", channel="web", topics=["*"])

        bus.publish("proactive", {"text": "休息一下吧"}, user_id="owner", channel="system")
        bus.publish("sleep_mutter", {"text": "zzZ"}, user_id="owner", channel="system")

        owner_ev = await asyncio.wait_for(c_owner.queue.get(), timeout=1.0)
        assert owner_ev is not None
        self.assertEqual(owner_ev["type"], "proactive")
        self.assertEqual(owner_ev["payload"]["text"], "休息一下吧")
        # sleep_mutter was filtered out by c_owner.topics, and alice must receive nothing
        self.assertTrue(c_owner.queue.empty())
        self.assertTrue(c_alice.queue.empty())
        self.assertTrue(bus.has_online_ws("owner"))
        self.assertFalse(bus.has_online_ws("bob"))

        bus.disconnect_ws(c_owner.conn_id)
        bus.disconnect_ws(c_alice.conn_id)

    async def test_device_capability_registration_and_reverse_rpc(self) -> None:
        bus = EventBus()
        conn_pc = bus.connect_ws("owner", channel="windows_probe", device_id="pc_jerry")
        conn_other = bus.connect_ws("alice", channel="esp32", device_id="esp_alice")

        bus.devices.register_capabilities(
            conn_pc.conn_id,
            "owner",
            "pc_jerry",
            [
                {
                    "name": "open_app",
                    "description": "Launch a desktop application",
                    "parameters": {"type": "object", "properties": {"target": {"type": "string"}}},
                    "risk": "safe",
                },
                {
                    "name": "shutdown",
                    "description": "Shut down PC",
                    "parameters": {"type": "object", "properties": {}},
                    "risk": "confirm",
                },
            ],
            device_name="Jerry PC",
            device_type="windows_pc",
            platform="Windows",
        )

        # Prompt context renders a compact passive index isolated to owner
        owner_ctx = bus.devices.format_online_capabilities_context("owner")
        self.assertIn("被动索引", owner_ctx)
        self.assertIn("日常闲聊严禁主动推销", owner_ctx)
        self.assertIn("Jerry PC (pc_jerry)", owner_ctx)
        self.assertIn("open_app [safe](target)", owner_ctx)
        self.assertIn("shutdown [confirm]", owner_ctx)
        self.assertNotIn("Launch a desktop application", owner_ctx)
        self.assertEqual(bus.devices.format_online_capabilities_context("alice"), "")

        async def mock_pc_client() -> None:
            ev = await conn_pc.queue.get()
            assert ev is not None
            self.assertEqual(ev["type"], "device_invoke")
            req_id = ev["payload"]["request_id"]
            # Cross-connection spoofed result must be rejected
            spoofed = bus.devices.resolve_invoke_result(
                conn_other.conn_id, req_id, ok=True, result={"spoofed": True}
            )
            self.assertFalse(spoofed)
            accepted = bus.devices.resolve_invoke_result(
                conn_pc.conn_id, req_id, ok=True, result={"launched": "notepad"}
            )
            self.assertTrue(accepted)

        responder = asyncio.create_task(mock_pc_client())
        rpc_res = await bus.devices.invoke_device_action(
            "owner", "pc_jerry", "open_app", {"target": "notepad"}, timeout_sec=2.0
        )
        await responder
        self.assertTrue(rpc_res["ok"])
        self.assertEqual(rpc_res["result"], {"launched": "notepad"})

        # Timeout test
        timeout_res = await bus.devices.invoke_device_action(
            "owner", "pc_jerry", "open_app", {"target": "slow"}, timeout_sec=0.06
        )
        self.assertFalse(timeout_res["ok"])
        self.assertIn("timed out", timeout_res["error"])

        # Disconnect must unregister capabilities & fail fast pending RPC
        pending_task = asyncio.create_task(
            bus.devices.invoke_device_action("owner", "pc_jerry", "open_app", {}, timeout_sec=5.0)
        )
        await asyncio.sleep(0.02)
        removed = bus.disconnect_ws(conn_pc.conn_id)
        self.assertEqual(removed, ["pc_jerry"])
        disconnect_res = await pending_task
        self.assertFalse(disconnect_res["ok"])
        self.assertIn("disconnected", disconnect_res["error"].lower())
        self.assertEqual(bus.devices.list_online_devices("owner"), [])

        bus.disconnect_ws(conn_other.conn_id)


if __name__ == "__main__":
    unittest.main()
