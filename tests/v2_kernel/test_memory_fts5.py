"""Tests for SQLite FTS5 trigram long-term memory, built-in tools, and prompt cache safety."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi.testclient import TestClient

from kernel.app import create_app
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.llm.output_parser import parse_structured_output
from kernel.llm.prompt_builder import build_static_system_prompt
from kernel.schemas import ChatRequest
from kernel.services.bond import BondService
from kernel.services.budget import BackgroundBudgetGuard
from kernel.services.chat_service import ChatService
from kernel.services.emotion import EmotionService
from kernel.services.habitat import HabitatService
from kernel.services.inner_mind import InnerMindService
from kernel.services.life import LifeService
from kernel.services.memory import MemoryService
from kernel.services.mutter import MutterAndVoiceService
from kernel.services.proactive import ProactiveService
from kernel.services.tasks import BackgroundTaskManager
from kernel.storage.database import SCHEMA_VERSION, KernelDatabase
from kernel.storage.migrate import migrate_v1_to_v2
from kernel.storage.repositories import KernelRepository
from kernel.tools import ToolContext, ToolRegistry, register_builtin_tools


class _StubLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def has_api_key(self) -> bool:
        return True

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
        self.calls.append({"messages": messages, "tools": tools})
        clean, action = parse_structured_output("[动作:开心] 记着呢，我们继续吧。")
        return {
            "reply": clean,
            "action": action.value,
            "tool_trace": [],
            "pending_approvals": [],
            "attachments": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            "model": "stub-fts5",
        }

    async def stream_with_tools(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        yield {"event": "done", "data": {"reply": "ok", "action": "neutral"}}

    async def complete_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"should_speak": False}


class TestMemoryFTS5(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "yui_kernel.db"
        self.config = KernelConfig(
            core_token="test-token",
            db_path=self.db_path,
            timezone="Europe/Madrid",
            bg_allowed_users=("owner",),
            bg_llm_daily_limit=10,
            llm_api_key="dummy-key",
        )
        self.db = KernelDatabase(self.db_path)
        self.db.init_schema()
        self.repo = KernelRepository(self.db)
        self.repo.ensure_ready()
        self.bus = EventBus()
        self.tasks = BackgroundTaskManager()
        self.tools = ToolRegistry()
        register_builtin_tools(self.tools)

    async def asyncTearDown(self) -> None:
        await self.tasks.shutdown(timeout=2.0)
        self.bus.close_all()
        self._tmp.cleanup()

    def test_schema_triggers_backfill_and_v1_migration_index(self) -> None:
        # 1. Verify memory_fts virtual table uses fts5 + trigram and schema version bumped
        with closing(self.db.connect()) as conn:
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'memory_fts'"
            ).fetchone()
            self.assertIsNotNone(row)
            sql_def = str(row["sql"]).lower()
            self.assertIn("fts5", sql_def)
            self.assertIn("trigram", sql_def)
            ver = conn.execute(
                "SELECT MAX(version) AS v FROM schema_migrations"
            ).fetchone()["v"]
            self.assertGreaterEqual(int(ver), SCHEMA_VERSION)

        # 2. Verify INSERT / UPDATE / reinforcement UPDATE / DELETE sync triggers
        m = self.repo.create_memory(
            "owner",
            "persona_e6ed39b6",
            content="喜欢晚上喝热可可",
            category="preference",
            keywords="饮品,可可",
        )
        mid = m["id"]
        hits = self.repo.search_memories_fts("owner", "热可可")
        self.assertEqual([h["id"] for h in hits], [mid])

        # Content & keyword update refreshes FTS index
        self.repo.update_memory(
            "owner",
            mid,
            content="喜欢深夜喝无糖乌龙茶",
            keywords="饮品,乌龙茶",
        )
        self.assertEqual(self.repo.search_memories_fts("owner", "热可可"), [])
        self.assertEqual([h["id"] for h in self.repo.search_memories_fts("owner", "乌龙茶")], [mid])

        # Reinforcement-only update preserves FTS index
        self.repo.update_memory("owner", mid, access_count=3, strength=1.4)
        self.assertEqual([h["id"] for h in self.repo.search_memories_fts("owner", "乌龙茶")], [mid])

        # Delete removes row from FTS index
        self.assertTrue(self.repo.delete_memory("owner", mid))
        with closing(self.db.connect()) as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM memory_fts WHERE rowid = ?", (mid,)
            ).fetchone()[0]
        self.assertEqual(cnt, 0)

        # 3. Verify startup backfill on a legacy v2 DB that did not yet have memory_fts
        pre_db_path = self.root / "pre_fts.db"
        with closing(sqlite3.connect(pre_db_path)) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE long_term_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL DEFAULT 'owner',
                    persona_id TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'fact',
                    content TEXT NOT NULL,
                    source_excerpt TEXT NOT NULL DEFAULT '',
                    keywords TEXT NOT NULL DEFAULT '',
                    importance REAL NOT NULL DEFAULT 0.6,
                    strength REAL NOT NULL DEFAULT 1.0,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL
                );
                INSERT INTO long_term_memories (
                    user_id, persona_id, category, content, keywords,
                    created_at, updated_at, last_accessed_at
                )
                VALUES (
                    'owner', 'persona_e6ed39b6', 'habit', '每周五晚上去游泳馆锻炼', '游泳,运动',
                    '2026-12-01T10:00:00Z', '2026-12-01T10:00:00Z', '2026-12-01T10:00:00Z'
                );
                """
            )
        upgraded_db = KernelDatabase(pre_db_path)
        upgraded_db.init_schema()
        upgraded_repo = KernelRepository(upgraded_db)
        backfilled = upgraded_repo.search_memories_fts("owner", "游泳馆")
        self.assertEqual(len(backfilled), 1)
        self.assertEqual(backfilled[0]["content"], "每周五晚上去游泳馆锻炼")
        self.assertEqual(upgraded_repo.rebuild_memory_fts(), 1)

        # 4. Verify v1 migration automatically populates memory_fts
        legacy_dir = self.root / "legacy_v1"
        legacy_dir.mkdir()
        (legacy_dir / "webui_config.json").write_text(
            json.dumps({"active_persona_id": "persona_e6ed39b6", "personas": []}),
            encoding="utf-8",
        )
        with closing(sqlite3.connect(legacy_dir / "yui.db")) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE long_term_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT, category TEXT, content TEXT,
                    source_excerpt TEXT, keywords TEXT, importance REAL, strength REAL, access_count INTEGER,
                    status TEXT, created_at TEXT, updated_at TEXT, last_accessed_at TEXT
                );
                INSERT INTO long_term_memories VALUES (
                    9, 'persona_e6ed39b6', 'preference', '早上习惯冲一杯埃塞俄比亚手冲咖啡', '',
                    '手冲咖啡,早餐', 0.85, 1.0, 1, 'active',
                    '2026-12-01 09:00:00', '2026-12-01 09:00:00', '2026-12-01 09:00:00'
                );
                """
            )
        migrated_path = self.root / "migrated.db"
        mig_res = migrate_v1_to_v2(legacy_dir, migrated_path)
        self.assertFalse(mig_res["skipped"])
        mig_repo = KernelRepository(KernelDatabase(migrated_path))
        mig_hits = mig_repo.search_memories_fts("owner", "手冲咖啡")
        self.assertEqual(len(mig_hits), 1)
        self.assertEqual(mig_hits[0]["id"], 9)

    def test_bilingual_fuzzy_short_fallback_sanitization_and_isolation(self) -> None:
        m1 = self.repo.create_memory(
            "owner",
            "persona_e6ed39b6",
            content="早上习惯喝手冲咖啡",
            category="preference",
            keywords="咖啡,早餐",
            importance=0.85,
        )
        m2 = self.repo.create_memory(
            "owner",
            "persona_e6ed39b6",
            content="使用 FastAPI 与 SQLite 写 Python 后端",
            category="fact",
            keywords="FastAPI,Python,C++",
            importance=0.8,
        )
        m3 = self.repo.create_memory(
            "owner",
            "persona_e6ed39b6",
            content="家里养了一只橘猫，喜欢学高数和 AI",
            category="fact",
            keywords="橘猫,高数,AI",
            importance=0.75,
        )
        m4 = self.repo.create_memory(
            "owner",
            "persona_e6ed39b6",
            content="最近工作压力大容易失眠，睡前要戴降噪耳机听白噪音",
            category="preference",
            keywords="失眠,耳机",
            importance=0.82,
        )
        m_arch = self.repo.create_memory(
            "owner",
            "persona_e6ed39b6",
            content="去年用过的旧键盘已经归档",
            category="fact",
            keywords="旧键盘",
            status="archived",
        )
        self.repo.create_memory(
            "alice",
            "persona_e6ed39b6",
            content="Alice 喜欢抹茶和手冲咖啡",
            category="preference",
            keywords="手冲咖啡",
        )

        # Chinese 3+ char fuzzy & natural sentence query
        hits_cn = self.repo.search_memories_fts("owner", "今天想喝点手冲咖啡呢")
        self.assertTrue(any(h["id"] == m1["id"] for h in hits_cn))
        self.assertTrue(all(h["user_id"] == "owner" for h in hits_cn))

        # English case-insensitive query
        hits_en = self.repo.search_memories_fts("owner", "fastapi")
        self.assertEqual([h["id"] for h in hits_en], [m2["id"]])
        self.assertEqual(hits_en[0]["match_source"], "fts5")

        # Mixed CN + EN query
        hits_mix = self.repo.search_memories_fts("owner", "写 Python 代码")
        self.assertEqual([h["id"] for h in hits_mix], [m2["id"]])

        # 1~2 char short-term LIKE fallback (trigram cannot index <3 chars)
        for short_q, expected_id in (
            ("咖啡", m1["id"]),
            ("高数", m3["id"]),
            ("猫", m3["id"]),
            ("AI", m3["id"]),
            ("失眠", m4["id"]),
            ("耳机", m4["id"]),
        ):
            short_hits = self.repo.search_memories_fts("owner", short_q)
            self.assertTrue(
                any(h["id"] == expected_id for h in short_hits),
                f"Expected short query {short_q!r} to recall #{expected_id}, got {short_hits}",
            )

        # Long Chinese sentence ending with 2-char keyword must still recall via tail-preserved fallback
        long_tail_hits = self.repo.search_memories_fts(
            "owner",
            "最近这阵子总是连轴转加班到半夜回来特别累然后又开始失眠",
        )
        self.assertTrue(any(h["id"] == m4["id"] for h in long_tail_hits))

        # Special FTS5 characters & boolean operators must never raise OperationalError
        for tricky_q in (
            '"OR" (C++) - * ? : / \\ %_',
            "C++",
            "NOT AND NEAR * ? : -",
            '""""',
        ):
            tricky_hits = self.repo.search_memories_fts("owner", tricky_q)
            self.assertIsInstance(tricky_hits, list)

        # Archived memories excluded by default, included when requested
        self.assertEqual(self.repo.search_memories_fts("owner", "旧键盘"), [])
        arch_hits = self.repo.search_memories_fts(
            "owner", "旧键盘", statuses=("active", "pinned", "archived")
        )
        self.assertEqual([h["id"] for h in arch_hits], [m_arch["id"]])

        # Multi-user isolation: alice does not see owner's FastAPI memory
        self.assertEqual(self.repo.search_memories_fts("alice", "fastapi"), [])

    async def test_memory_tools_deduplication_and_static_schema_order(self) -> None:
        reg_a = ToolRegistry()
        reg_b = ToolRegistry()
        register_builtin_tools(reg_a)
        register_builtin_tools(reg_b)

        schemas_a = reg_a.export_openai_schemas()
        schemas_b = reg_b.export_openai_schemas()
        self.assertEqual(schemas_a, schemas_b)
        names = [s["function"]["name"] for s in schemas_a]
        self.assertEqual(names, sorted(names))
        self.assertIn("yui_save_memory", names)
        self.assertIn("yui_search_memory", names)

        ctx = ToolContext(
            user_id="owner",
            channel="lingyuan_study",
            persona_id="persona_e6ed39b6",
            repo=self.repo,
            bus=self.bus,
            config=self.config,
        )
        saved = await reg_a.execute_tool(
            "yui_save_memory",
            {
                "content": "每天晚上十一点半准备睡觉",
                "tags": ["作息", "睡眠"],
                "category": "preference",
                "importance": 0.8,
            },
            ctx,
        )
        self.assertTrue(saved["ok"])
        self.assertFalse(saved["deduplicated"])
        mem_id = saved["memory"]["id"]

        # Saving near-duplicate merges tags & elevates importance/pinned without creating second row
        dup = await reg_a.execute_tool(
            "yui_save_memory",
            {
                "content": "每天晚上十一点半准备睡觉",
                "tags": ["晚睡"],
                "importance": 0.95,
                "pinned": True,
            },
            ctx,
        )
        self.assertTrue(dup["ok"])
        self.assertTrue(dup["deduplicated"])
        self.assertEqual(dup["memory"]["id"], mem_id)
        self.assertEqual(dup["memory"]["status"], "pinned")
        self.assertIn("晚睡", dup["memory"]["keywords"])

        searched = await reg_a.execute_tool(
            "yui_search_memory",
            {"query": "十一点半", "limit": 5},
            ctx,
        )
        self.assertTrue(searched["ok"])
        self.assertEqual(searched["count"], 1)
        self.assertEqual(searched["memories"][0]["id"], mem_id)

        # User isolation via tool context
        guest_ctx = ToolContext(
            user_id="guest",
            channel="web",
            persona_id="persona_e6ed39b6",
            repo=self.repo,
            bus=self.bus,
            config=self.config,
        )
        guest_search = await reg_a.execute_tool(
            "yui_search_memory", {"query": "十一点半"}, guest_ctx
        )
        self.assertTrue(guest_search["ok"])
        self.assertEqual(guest_search["count"], 0)

    async def test_chat_prompt_cache_injects_recalled_memory_only_in_tail_user_turn(self) -> None:
        llm = _StubLLM()
        budget = BackgroundBudgetGuard(self.config, self.repo, self.bus)
        emotion = EmotionService(self.db, self.config)
        habitat = HabitatService(self.repo, self.bus, self.config)
        memory = MemoryService(self.repo, llm, budget, self.config)
        life = LifeService(self.db, self.repo, memory, llm, budget, self.config)
        bond = BondService(self.db, self.repo, emotion, memory, llm, budget, self.bus, self.config)
        inner_mind = InnerMindService(
            self.db, self.repo, habitat, memory, llm, self.tools, budget, self.bus, self.config
        )
        proactive = ProactiveService(
            self.repo,
            llm,
            budget,
            self.bus,
            self.config,
            emotion=emotion,
            habitat=habitat,
            memory=memory,
            life=life,
            bond=bond,
            inner_mind=inner_mind,
        )
        chat = ChatService(
            self.repo,
            llm,
            self.tools,
            self.bus,
            self.config,
            self.tasks,
            emotion=emotion,
            habitat=habitat,
            memory=memory,
            life=life,
            bond=bond,
            inner_mind=inner_mind,
            proactive=proactive,
            mutter=MutterAndVoiceService(self.bus),
        )

        secret_fact = "考试前夜总喜欢喝冰镇燕麦拿铁提神"
        memory.create_memory(
            "owner",
            self.config.default_persona_id,
            content=secret_fact,
            category="preference",
            keywords="燕麦拿铁,提神",
            importance=0.9,
        )
        persona = self.repo.ensure_default_persona(self.config.default_persona_id)
        expected_sys = build_static_system_prompt(persona)

        # Turn 1 triggers FTS5 recall and injects into latest user message
        query1 = "今晚熬夜复习，要不要来杯燕麦拿铁"
        resp1 = await chat.handle_chat(
            ChatRequest(user_id="owner", channel="lingyuan_study", message=query1)
        )
        self.assertTrue(resp1.ok)
        await self.tasks.wait_all(timeout=2.0)

        m1 = llm.calls[0]["messages"]
        self.assertEqual(m1[0]["role"], "system")
        self.assertEqual(m1[0]["content"], expected_sys)
        self.assertNotIn(secret_fact, m1[0]["content"])
        tail1 = m1[-1]["content"]
        self.assertIn("[相关长期记忆]", tail1)
        self.assertIn(secret_fact, tail1)
        self.assertLess(tail1.index("[相关长期记忆]"), tail1.index(query1))

        # Turn 2 keeps system prompt byte-identical and history free of transient memory blocks
        query2 = "再帮我回忆下燕麦拿铁那条习惯"
        resp2 = await chat.handle_chat(
            ChatRequest(user_id="owner", channel="discord", message=query2)
        )
        self.assertTrue(resp2.ok)
        await self.tasks.wait_all(timeout=2.0)

        m2 = llm.calls[1]["messages"]
        self.assertEqual(m2[0]["content"], m1[0]["content"])
        for hist_msg in m2[1:-1]:
            self.assertNotIn("[相关长期记忆]", str(hist_msg.get("content")))
            self.assertNotIn(secret_fact, str(hist_msg.get("content")))

        tail2 = m2[-1]["content"]
        self.assertIn("[相关长期记忆]", tail2)
        self.assertIn(secret_fact, tail2)
        self.assertLess(tail2.index("[相关长期记忆]"), tail2.index(query2))

        # Persisted chat_messages must never store injected memory context
        persisted = self.repo.get_recent_messages("owner", limit=10)
        for row in persisted:
            self.assertNotIn("[相关长期记忆]", row["content"])
            self.assertNotIn(secret_fact, row["content"])

        # Disabling memory_enabled suppresses FTS5 memory injection
        self.repo.update_profile("owner", memory_enabled=False)
        await chat.handle_chat(
            ChatRequest(user_id="owner", channel="web", message="还要喝燕麦拿铁吗")
        )
        await self.tasks.wait_all(timeout=2.0)
        m3 = llm.calls[2]["messages"]
        self.assertNotIn("[相关长期记忆]", m3[-1]["content"])
        self.assertNotIn(secret_fact, m3[-1]["content"])

    async def test_cross_persona_isolation_crud_fts_and_tools(self) -> None:
        budget = BackgroundBudgetGuard(self.config, self.repo, self.bus)
        memory = MemoryService(self.repo, _StubLLM(), budget, self.config)

        # Default persona_id falls back cleanly to 'default' when omitted
        m_default = self.repo.create_memory("owner", content="默认角色记住用户喜欢安静看书")
        self.assertEqual(m_default["persona_id"], "default")
        m_default_svc = memory.create_memory("owner", content="默认角色习惯早上做笔记")
        self.assertEqual(m_default_svc["persona_id"], "default")

        # Same user_id writes overlapping keywords into persona_a and persona_b
        mem_a_fts = memory.create_memory(
            "owner",
            "persona_a",
            content="喜欢抹茶提拉米苏，常戴耳机听古典乐，偶尔失眠",
            category="preference",
            keywords="抹茶提拉米苏,失眠,耳机",
            importance=0.9,
        )
        mem_b_fts = memory.create_memory(
            "owner",
            "persona_b",
            content="在 persona_b 设定里喜欢戴有线耳机跑步，从来不失眠",
            category="preference",
            keywords="耳机,跑步,失眠",
            importance=0.85,
        )

        # Both FTS5 (3+ chars) and short-word LIKE (2 chars) recall stay strictly isolated
        a_fts_hits = self.repo.search_memories_fts("owner", "提拉米苏", persona_id="persona_a")
        self.assertEqual([h["id"] for h in a_fts_hits], [mem_a_fts["id"]])
        self.assertEqual(
            self.repo.search_memories_fts("owner", "提拉米苏", persona_id="persona_b"), []
        )

        # Querying literal persona_b under persona_a returns nothing (persona_id not tokenized)
        self.assertEqual(
            self.repo.search_memories_fts("owner", "persona_b", persona_id="persona_a"), []
        )

        a_short = memory.recall_memories(
            "owner", "persona_a", "耳机", reinforce=False
        )
        b_short = memory.recall_memories(
            "owner", "persona_b", "耳机", reinforce=False
        )
        self.assertEqual([m["id"] for m in a_short], [mem_a_fts["id"]])
        self.assertEqual([m["id"] for m in b_short], [mem_b_fts["id"]])

        # Cross-persona single-row get / update / delete must be blocked without affecting target
        self.assertIsNone(self.repo.get_memory("owner", mem_a_fts["id"], persona_id="persona_b"))
        self.assertIsNone(
            memory.update_memory(
                "owner",
                mem_a_fts["id"],
                persona_id="persona_b",
                content="篡改内容",
            )
        )
        self.assertFalse(memory.delete_memory("owner", mem_a_fts["id"], persona_id="persona_b"))
        still_a = self.repo.get_memory("owner", mem_a_fts["id"], persona_id="persona_a")
        self.assertIsNotNone(still_a)
        self.assertEqual(still_a["content"], mem_a_fts["content"])

        # Tool layer enforces persona isolation (no cross-persona dedup or search bleed)
        ctx_a = ToolContext(
            user_id="owner",
            channel="web",
            persona_id="persona_a",
            repo=self.repo,
            bus=self.bus,
            config=self.config,
        )
        ctx_b = ToolContext(
            user_id="owner",
            channel="web",
            persona_id="persona_b",
            repo=self.repo,
            bus=self.bus,
            config=self.config,
        )
        tool_a = await self.tools.execute_tool(
            "yui_save_memory",
            {"content": "周末习惯去海边灯塔散步", "tags": ["灯塔", "散步"]},
            ctx_a,
        )
        tool_b = await self.tools.execute_tool(
            "yui_save_memory",
            {"content": "周末习惯去海边灯塔散步", "tags": ["灯塔", "海风"]},
            ctx_b,
        )
        self.assertFalse(tool_a["deduplicated"])
        self.assertFalse(tool_b["deduplicated"])
        self.assertNotEqual(tool_a["memory"]["id"], tool_b["memory"]["id"])

        search_b = await self.tools.execute_tool(
            "yui_search_memory", {"query": "海边灯塔"}, ctx_b
        )
        self.assertEqual([m["id"] for m in search_b["memories"]], [tool_b["memory"]["id"]])

        # Deleting/updating persona_a does not affect persona_b
        self.assertTrue(memory.delete_memory("owner", mem_a_fts["id"], persona_id="persona_a"))
        self.assertEqual(
            [h["id"] for h in self.repo.search_memories_fts("owner", "失眠", persona_id="persona_b")],
            [mem_b_fts["id"]],
        )


class TestMemoryPersonaRoutesAndLegacyMigration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_legacy_db_missing_persona_id_column_upgrades_cleanly(self) -> None:
        # Case A: legacy table with user_id but missing persona_id and containing NULL keywords
        db_a_path = self.root / "legacy_no_persona.db"
        with closing(sqlite3.connect(db_a_path)) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE long_term_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL DEFAULT 'owner',
                    category TEXT DEFAULT 'preference',
                    content TEXT NOT NULL,
                    source_excerpt TEXT,
                    keywords TEXT,
                    importance REAL NOT NULL DEFAULT 0.7,
                    strength REAL NOT NULL DEFAULT 1.0,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL
                );
                INSERT INTO long_term_memories (
                    user_id, category, content, source_excerpt, keywords,
                    importance, strength, access_count, status,
                    created_at, updated_at, last_accessed_at
                )
                VALUES (
                    'owner', 'preference', '夜间工作时容易失眠，喜欢听雨声白噪音', NULL, NULL,
                    0.85, 1.0, 0, 'active',
                    '2026-10-01T12:00:00Z', '2026-10-01T12:00:00Z', '2026-10-01T12:00:00Z'
                );
                """
            )

        db_a = KernelDatabase(db_a_path)
        db_a.init_schema()
        db_a.init_schema(force=True)  # Idempotent second upgrade run
        repo_a = KernelRepository(db_a)

        with closing(db_a.connect()) as conn:
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(long_term_memories)").fetchall()}
            idxs = {
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'long_term_memories'"
                ).fetchall()
            }
        self.assertIn("persona_id", cols)
        self.assertIn("idx_ltm_user_persona_status", idxs)
        self.assertIn("idx_ltm_persona_status", idxs)

        rows_default = repo_a.list_memories("owner", persona_id="default")
        self.assertEqual(len(rows_default), 1)
        self.assertEqual(rows_default[0]["persona_id"], "default")

        # Backfilled FTS5 (3+ chars) and short-word LIKE work under persona_id='default', isolated from 'persona_b'
        self.assertEqual(len(repo_a.search_memories_fts("owner", "白噪音", persona_id="default")), 1)
        self.assertEqual(len(repo_a.search_memories_fts("owner", "失眠", persona_id="default")), 1)
        self.assertEqual(repo_a.search_memories_fts("owner", "白噪音", persona_id="persona_b"), [])

        # Subsequent CRUD works normally
        created = repo_a.create_memory("owner", content="新添加的默认角色习惯")
        updated = repo_a.update_memory(
            "owner", created["id"], persona_id="default", content="更新后的手冲咖啡偏好"
        )
        self.assertIsNotNone(updated)
        self.assertEqual(
            [h["id"] for h in repo_a.search_memories_fts("owner", "手冲咖啡", persona_id="default")],
            [created["id"]],
        )
        self.assertTrue(repo_a.delete_memory("owner", created["id"], persona_id="default"))

        # Case B: legacy table missing both user_id and persona_id
        db_b_path = self.root / "legacy_no_user_no_persona.db"
        with closing(sqlite3.connect(db_b_path)) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE long_term_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL DEFAULT 'fact',
                    content TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 0.6,
                    strength REAL NOT NULL DEFAULT 1.0,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL
                );
                INSERT INTO long_term_memories (
                    category, content, importance, strength, access_count, status,
                    created_at, updated_at, last_accessed_at
                )
                VALUES (
                    'fact', '周末常去老城区书店', 0.8, 1.0, 0, 'active',
                    '2026-10-02T09:00:00Z', '2026-10-02T09:00:00Z', '2026-10-02T09:00:00Z'
                );
                """
            )
        db_b = KernelDatabase(db_b_path)
        db_b.init_schema()
        repo_b = KernelRepository(db_b)
        b_hits = repo_b.search_memories_fts("owner", "老城区书店", persona_id="default")
        self.assertEqual(len(b_hits), 1)
        self.assertEqual(b_hits[0]["user_id"], "owner")
        self.assertEqual(b_hits[0]["persona_id"], "default")

    def test_cross_persona_http_routes_isolation(self) -> None:
        token = "persona-route-token"
        headers = {"Authorization": f"Bearer {token}"}
        cfg = KernelConfig(
            core_token=token,
            db_path=self.root / "routes.db",
            timezone="Europe/Madrid",
            scheduler_enabled=False,
            enabled_plugins=(),
            llm_api_key="dummy-key",
        )
        app = create_app(cfg, llm_client=_StubLLM(), start_scheduler=False)
        with TestClient(app) as client:
            c_a = client.post(
                "/v1/memory",
                headers=headers,
                json={
                    "user_id": "owner",
                    "persona_id": "persona_a",
                    "content": "喜欢在书房戴蓝牙耳机写代码",
                    "keywords": ["蓝牙耳机", "耳机"],
                },
            )
            c_b = client.post(
                "/v1/memory",
                headers=headers,
                json={
                    "user_id": "owner",
                    "persona_id": "persona_b",
                    "content": "习惯戴复古有线耳机散步",
                    "keywords": ["复古耳机", "耳机"],
                },
            )
            self.assertEqual(c_a.status_code, 200)
            self.assertEqual(c_b.status_code, 200)
            id_a = c_a.json()["memory"]["id"]
            id_b = c_b.json()["memory"]["id"]

            # Cross-persona PATCH / DELETE returns 404
            p_wrong = client.patch(
                f"/v1/memory/{id_a}",
                headers=headers,
                json={"user_id": "owner", "persona_id": "persona_b", "status": "pinned"},
            )
            self.assertEqual(p_wrong.status_code, 404)

            d_wrong = client.delete(
                f"/v1/memory/{id_a}?user_id=owner&persona_id=persona_b",
                headers=headers,
            )
            self.assertEqual(d_wrong.status_code, 404)

            # Recall isolates persona_a vs persona_b
            rec_a = client.post(
                "/v1/memory/recall",
                headers=headers,
                json={"user_id": "owner", "persona_id": "persona_a", "query": "耳机"},
            ).json()
            rec_b = client.post(
                "/v1/memory/recall",
                headers=headers,
                json={"user_id": "owner", "persona_id": "persona_b", "query": "耳机"},
            ).json()
            self.assertEqual([m["id"] for m in rec_a["memories"]], [id_a])
            self.assertEqual([m["id"] for m in rec_b["memories"]], [id_b])

            # Delete with matching persona_id succeeds and leaves persona_b intact
            d_ok = client.delete(
                f"/v1/memory/{id_a}?user_id=owner&persona_id=persona_a",
                headers=headers,
            )
            self.assertEqual(d_ok.status_code, 200)
            list_b = client.get(
                "/v1/memory?user_id=owner&persona_id=persona_b", headers=headers
            ).json()
            self.assertEqual([m["id"] for m in list_b["memories"]], [id_b])


if __name__ == "__main__":
    unittest.main()
