"""Unit tests for SQLite WAL storage, cross-channel sharing, and user_id isolation."""

import tempfile
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path

from kernel.storage import KernelDatabase, KernelRepository


class TestStorageIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "kernel.db"
        self.db = KernelDatabase(self.db_path)
        self.db.init_schema()
        self.repo = KernelRepository(self.db)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_wal_mode_enabled(self) -> None:
        with closing(self.db.connect()) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")

    def test_cross_channel_sharing_and_multi_user_isolation(self) -> None:
        self.repo.ensure_default_persona("persona_e6ed39b6")
        owner_prof = self.repo.get_or_create_profile("owner")
        alice_prof = self.repo.get_or_create_profile("alice", default_timezone="Asia/Shanghai")
        self.assertEqual(owner_prof["timezone"], "Europe/Madrid")
        self.assertEqual(alice_prof["timezone"], "Asia/Shanghai")

        # Same user_id across different channels shares chat history & memories
        self.repo.add_message(
            user_id="owner",
            persona_id="persona_e6ed39b6",
            channel="lingyuan_study",
            role="user",
            content="我在复习数学",
        )
        self.repo.add_message(
            user_id="owner",
            persona_id="persona_e6ed39b6",
            channel="discord",
            role="assistant",
            content="加油呀",
            action="happy",
        )
        self.repo.add_message(
            user_id="alice",
            persona_id="persona_e6ed39b6",
            channel="web",
            role="user",
            content="Alice secret",
        )

        owner_msgs = self.repo.get_recent_messages("owner", limit=10)
        alice_msgs = self.repo.get_recent_messages("alice", limit=10)
        self.assertEqual(len(owner_msgs), 2)
        self.assertEqual([m["channel"] for m in owner_msgs], ["lingyuan_study", "discord"])
        self.assertEqual(owner_msgs[1]["action"], "happy")
        self.assertEqual(len(alice_msgs), 1)
        self.assertEqual(alice_msgs[0]["content"], "Alice secret")

        # Memories isolated per user_id
        mem_owner = self.repo.create_memory("owner", "persona_e6ed39b6", content="喜欢无糖拿铁")
        mem_alice = self.repo.create_memory("alice", "persona_e6ed39b6", content="喜欢抹茶")
        self.assertEqual(len(self.repo.list_memories("owner")), 1)
        self.assertIsNone(self.repo.get_memory("owner", mem_alice["id"]))
        self.assertFalse(self.repo.delete_memory("owner", mem_alice["id"]))
        self.assertIsNotNone(self.repo.get_memory("owner", mem_owner["id"]))

        # Presence isolated per user_id
        self.repo.set_active("owner")
        self.assertEqual(self.repo.get_presence("owner")["status"], "AT_PC")
        self.assertEqual(self.repo.get_presence("alice")["status"], "AWAY")

        # Reminders isolated per user_id and claimed atomically
        rem_owner = self.repo.create_reminder(
            "owner", title="喝水", due_at="2026-12-14 17:00:00", repeat_rule="none"
        )
        self.repo.create_reminder(
            "alice", title="开会", due_at="2026-12-14 17:00:00", repeat_rule="daily"
        )
        claimed = self.repo.claim_due_reminders("owner", datetime(2026, 12, 14, 17, 5, 0))
        self.assertEqual(len(claimed), 1)
        self.assertEqual(claimed[0]["id"], rem_owner["id"])
        self.assertEqual(self.repo.get_reminder("owner", rem_owner["id"])["status"], "fired")
        # Alice's reminder must remain pending
        self.assertEqual(len(self.repo.list_reminders("alice", status="pending")), 1)

    def test_background_llm_daily_limit_counting(self) -> None:
        self.repo.record_usage(
            user_id="owner",
            channel="web",
            source="chat",
            model="deepseek-chat",
            is_background=False,
            prompt_tokens=1000,
            completion_tokens=100,
            cached_tokens=800,
            usage_date="2026-12-14",
        )
        self.repo.record_usage(
            user_id="owner",
            channel="system",
            source="proactive",
            model="deepseek-chat",
            is_background=True,
            prompt_tokens=500,
            completion_tokens=50,
            cached_tokens=200,
            usage_date="2026-12-14",
        )
        self.repo.record_usage(
            user_id="owner",
            channel="system",
            source="cyber_reflection",
            model="deepseek-chat",
            is_background=True,
            requests=2,
            prompt_tokens=400,
            completion_tokens=40,
            usage_date="2026-12-14",
        )
        # Interactive calls must NOT count toward background daily limit
        self.assertEqual(self.repo.count_daily_background_llm_calls("2026-12-14"), 3)
        stats = self.repo.get_usage_stats(scope="day", user_id="owner", now_date="2026-12-14")
        self.assertEqual(stats["requests"], 4)
        self.assertEqual(stats["background_requests"], 3)
        self.assertAlmostEqual(stats["cache_hit_rate"], 1000 / 1900)


if __name__ == "__main__":
    unittest.main()
