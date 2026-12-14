"""Tests for idempotent read-only v1 -> v2 SQLite/JSON migration."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from kernel.storage import KernelDatabase, KernelRepository
from kernel.storage.migrate import migrate_v1_to_v2

REPO_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestMigration(unittest.TestCase):
    def test_synthetic_v1_migration_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "legacy"
            legacy.mkdir()
            target_db = root / "yui_kernel.db"

            # Synthetic webui_config.json (including secrets that must NOT be copied)
            (legacy / "webui_config.json").write_text(
                json.dumps(
                    {
                        "active_persona_id": "persona_e6ed39b6",
                        "personas": [
                            {
                                "id": "persona_e6ed39b6",
                                "name": "零源",
                                "system_prompt": "你是零源。",
                            }
                        ],
                        "llm": {"api_key": "SECRET_KEY_DO_NOT_MIGRATE"},
                        "weather": {"enabled": True, "city": "Madrid"},
                    }
                ),
                encoding="utf-8",
            )

            # Synthetic chat_history.db with non-1 starting id
            with closing(sqlite3.connect(legacy / "chat_history.db")) as conn, conn:
                conn.execute(
                    """CREATE TABLE chat_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        role TEXT NOT NULL, content TEXT NOT NULL,
                        source TEXT NOT NULL, created_at TEXT NOT NULL, meta TEXT NOT NULL DEFAULT ''
                    )"""
                )
                conn.execute(
                    "INSERT INTO chat_messages (id, role, content, source, created_at, meta) VALUES (?, ?, ?, ?, ?, ?)",
                    (105, "assistant", "早安", "discord", "2026-12-01 09:00:00", '{"action": "happy"}'),
                )

            # Synthetic reminders.db
            with closing(sqlite3.connect(legacy / "reminders.db")) as conn, conn:
                conn.execute(
                    """CREATE TABLE reminders (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, note TEXT NOT NULL,
                        due_at TEXT NOT NULL, repeat_rule TEXT NOT NULL, status TEXT NOT NULL,
                        source TEXT NOT NULL, created_at TEXT NOT NULL, fired_at TEXT NOT NULL
                    )"""
                )
                conn.execute(
                    "INSERT INTO reminders VALUES (7, '休息', '', '2026-12-01 10:00:00', 'none', 'pending', 'chat', '2026-12-01 09:50:00', '')"
                )

            # Synthetic yui.db
            with closing(sqlite3.connect(legacy / "yui.db")) as conn, conn:
                conn.executescript(
                    """
                    CREATE TABLE user_state (id INTEGER PRIMARY KEY, status TEXT, last_active_at TEXT, last_left_at TEXT, last_greeted_at TEXT);
                    INSERT INTO user_state VALUES (1, 'AT_PC', '2026-12-01T09:00:00Z', '', '');
                    CREATE TABLE long_term_memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT, category TEXT, content TEXT,
                        source_excerpt TEXT, keywords TEXT, importance REAL, strength REAL, access_count INTEGER,
                        status TEXT, created_at TEXT, updated_at TEXT, last_accessed_at TEXT
                    );
                    INSERT INTO long_term_memories VALUES (42, 'persona_e6ed39b6', 'preference', '喜欢热美式', '', '咖啡', 0.8, 1.0, 2, 'active', '2026-12-01 09:00:00', '2026-12-01 09:00:00', '2026-12-01 09:00:00');
                    CREATE TABLE memory_meta (key TEXT PRIMARY KEY, value TEXT);
                    INSERT INTO memory_meta VALUES ('last_extracted_chat_id:persona_e6ed39b6', '105');
                    """
                )

            # Synthetic token_usage
            usage_dir = legacy / "token_usage" / "2026" / "12"
            usage_dir.mkdir(parents=True)
            (usage_dir / "01.json").write_text(
                json.dumps(
                    {
                        "requests": 3,
                        "prompt_tokens": 300,
                        "completion_tokens": 50,
                        "cached_tokens": 200,
                        "total_tokens": 350,
                        "by_model": {
                            "deepseek-chat": {
                                "requests": 3,
                                "prompt_tokens": 300,
                                "completion_tokens": 50,
                                "cached_tokens": 200,
                                "total_tokens": 350,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            dry = migrate_v1_to_v2(legacy, target_db, dry_run=True)
            self.assertFalse(dry["skipped"])
            self.assertTrue(dry["dry_run"])
            self.assertFalse(target_db.exists())
            self.assertEqual(dry["counts"]["chat_messages"], 1)
            self.assertEqual(dry["counts"]["long_term_memories"], 1)

            res = migrate_v1_to_v2(legacy, target_db)
            self.assertFalse(res["skipped"])
            self.assertEqual(res["counts"]["chat_messages"], 1)
            self.assertEqual(res["counts"]["long_term_memories"], 1)
            self.assertEqual(res["counts"]["reminders"], 1)
            self.assertEqual(res["counts"]["usage_records"], 1)

            # Verify preserved IDs, channel mapping, timezone, and secret exclusion
            repo = KernelRepository(KernelDatabase(target_db))
            profile = repo.get_or_create_profile("owner")
            self.assertEqual(profile["timezone"], "Europe/Madrid")
            self.assertEqual(profile["city"], "Madrid")
            self.assertNotIn("SECRET_KEY_DO_NOT_MIGRATE", json.dumps(profile))

            msgs = repo.get_recent_messages("owner", limit=10)
            self.assertEqual(msgs[0]["id"], 105)
            self.assertEqual(msgs[0]["channel"], "discord")
            self.assertEqual(msgs[0]["action"], "happy")

            mems = repo.list_memories("owner")
            self.assertEqual(mems[0]["id"], 42)
            self.assertEqual(repo.get_memory_meta("owner", "last_extracted_chat_id:persona_e6ed39b6"), "105")

            # Second run must be idempotent no-op
            res2 = migrate_v1_to_v2(legacy, target_db)
            self.assertTrue(res2["skipped"])
            self.assertEqual(res2["reason"], "already_migrated")
            self.assertEqual(len(repo.get_recent_messages("owner", limit=10)), 1)

    def test_live_repo_data_readonly_migration_into_temp(self) -> None:
        if not (REPO_DATA_DIR / "yui.db").is_file():
            self.skipTest("Legacy data/yui.db not present")

        watched = [
            p
            for p in (
                REPO_DATA_DIR / "yui.db",
                REPO_DATA_DIR / "chat_history.db",
                REPO_DATA_DIR / "reminders.db",
                REPO_DATA_DIR / "webui_config.json",
            )
            if p.is_file()
        ]
        before_hashes = {p: _sha256(p) for p in watched}

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "yui_kernel.db"
            res = migrate_v1_to_v2(REPO_DATA_DIR, target)
            self.assertFalse(res["skipped"])
            self.assertEqual(res["counts"]["long_term_memories"], 29)
            self.assertEqual(res["counts"]["chat_messages"], 212)
            self.assertEqual(res["counts"]["personas"], 3)

            repo = KernelRepository(KernelDatabase(target))
            profile = repo.get_or_create_profile("owner")
            self.assertEqual(profile["active_persona_id"], "persona_e6ed39b6")
            self.assertEqual(profile["timezone"], "Europe/Madrid")
            self.assertEqual(
                repo.get_memory_meta("owner", "last_extracted_chat_id:persona_e6ed39b6"),
                "309",
            )

        after_hashes = {p: _sha256(p) for p in watched}
        self.assertEqual(before_hashes, after_hashes, "Legacy files must remain untouched")


if __name__ == "__main__":
    unittest.main()
