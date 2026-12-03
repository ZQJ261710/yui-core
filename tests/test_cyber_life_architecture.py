import gc
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import chat_store, db, device_hub, llm, pc_tools, proactive_engine
from brain import reminder_engine, time_utils, token_tracker, weather_engine, webui_api, webui_store
from brain.cyber import autonomy, context_assembler, habitat, inner_mind
from brain.cyber.event_bus import EventBus


_NOW = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)
_VITALS = {
    "cpu_percent": 20.0,
    "memory_percent": 40.0,
    "battery_percent": 90,
    "on_ac_power": True,
}
_TOPIC = "Moth navigation"
_QUERY = "how moths navigate by moonlight"
_DISCOVERY = {
    "title": "Moths and moonlight",
    "summary": "Some moths use celestial light to orient themselves.",
    "source_url": "https://example.test/moths",
    "thought": "I want to learn how artificial light affects them.",
}
_IMPRESSION = {
    "content": "The user enjoys reading about nocturnal animals",
    "category": "preference",
    "confidence": 0.9,
}
_REFLECTION = {
    "title": "A quiet afternoon",
    "journal": "We talked about how moths find their way.",
    "mood": "Curious",
    "new_impressions": [_IMPRESSION],
}


class EventBusTests(unittest.TestCase):
    def test_exact_and_wildcard_subscriptions_can_be_removed(self):
        bus = EventBus()
        exact = Mock()
        wildcard = Mock()
        unsubscribe_exact = bus.subscribe("discovery", exact)
        unsubscribe_wildcard = bus.subscribe("*", wildcard)

        discovery = bus.publish("discovery", {"id": 7}, source="test")
        reflection = bus.publish("reflection")
        exact.assert_called_once_with(discovery)
        self.assertEqual([args[0] for args, _ in wildcard.call_args_list], [discovery, reflection])
        self.assertEqual((discovery.payload, discovery.source), ({"id": 7}, "test"))

        unsubscribe_exact()
        replacement = Mock()
        bus.subscribe("discovery", replacement)
        unsubscribe_exact()
        unsubscribe_wildcard()
        next_discovery = bus.publish("discovery")
        replacement.assert_called_once_with(next_discovery)
        self.assertEqual(exact.call_count, 1)
        self.assertEqual(wildcard.call_count, 2)

    def test_subscriber_exception_does_not_interrupt_dispatch(self):
        bus = EventBus()
        broken = Mock(side_effect=RuntimeError("subscriber failed"))
        exact = Mock()
        wildcard = Mock()
        bus.subscribe("discovery", broken)
        bus.subscribe("discovery", exact)
        bus.subscribe("*", wildcard)

        event = bus.publish("discovery")
        broken.assert_called_once_with(event)
        exact.assert_called_once_with(event)
        wildcard.assert_called_once_with(event)
        self.assertEqual(bus.recent(), [event.to_dict()])

    def test_recent_is_bounded_newest_first_and_filters_before_limiting(self):
        bus = EventBus()
        for index in range(105):
            kind = "even" if index % 2 == 0 else "odd"
            bus.publish(kind, {"index": index})

        self.assertEqual(
            [event["payload"]["index"] for event in bus.recent(limit=105)],
            list(range(104, 4, -1)),
        )
        self.assertEqual(
            [event["payload"]["index"] for event in bus.recent(limit=3, kind="odd")],
            [103, 101, 99],
        )
        self.assertEqual(bus.recent(limit=0), [])
        self.assertEqual(bus.recent(kind="unknown"), [])


class HabitatTests(unittest.TestCase):
    def test_senses_awake_desk_late_night_away_and_rainy_rooms(self):
        read_vitals = self.enterContext(patch.object(habitat, "read_host_vitals"))
        get_weather = self.enterContext(patch.object(weather_engine, "get_cached_weather"))
        get_state = self.enterContext(patch.object(db, "get_user_state"))
        self.enterContext(patch.object(device_hub, "list_devices", return_value=[
            {"id": "desk", "online": True},
            {"id": "phone", "online": False},
        ]))
        window = {"process_name": "Code.EXE", "window_title": "editor.exe", "scene": "coding"}
        cases = (
            ("AT_PC", 14, 20, "晴", "sunny_desk", "calm_presence"),
            ("AT_PC", 14, 65, "晴", "desk_corner", "warm_focus"),
            ("AT_PC", 2, 65, "晴", "late_night_corner", "gentle_vigil"),
            ("AWAY", 14, 65, "晴", "digital_library", "wandering"),
            ("AWAY", 23, 65, "晴", "starlight_archive", "quiet_waiting"),
            ("AT_PC", 14, 20, "小雨", "rain_window", "cozy_rain"),
        )
        for status, hour, cpu, condition, room, atmosphere in cases:
            with self.subTest(status=status, hour=hour, room=room):
                now = _NOW.replace(hour=hour)
                get_state.return_value = {"status": status}
                get_weather.return_value = {"condition": condition}
                read_vitals.return_value = {**_VITALS, "cpu_percent": cpu}

                snapshot = habitat.sense_cyber_habitat(now=now, active_window=window)
                self.assertEqual(snapshot["room_id"], room)
                self.assertEqual(snapshot["atmosphere"], atmosphere)
                self.assertEqual(snapshot["time_label"], now.strftime("%H:%M"))
                self.assertEqual(snapshot["user_status"], status)
                self.assertEqual(snapshot["weather_summary"], condition)
                self.assertEqual(snapshot["host_vitals"], read_vitals.return_value)
                self.assertEqual([device["id"] for device in snapshot["online_devices"]], ["desk"])
                self.assertTrue(snapshot["sensation_line"].strip())
                self.assertNotIn(".exe", snapshot["sensation_line"].casefold())
                formatted = habitat.format_habitat_context(snapshot)
                self.assertIn(snapshot["room_name"], formatted)
                self.assertIn(snapshot["sensation_line"], formatted)
                self.assertNotIn(".exe", formatted.casefold())


class _CyberTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(gc.collect)
        data = Path(temp.name)
        self.enterContext(patch.object(db, "DB_PATH", data / "yui.db"))
        self.enterContext(patch.object(chat_store, "CHAT_DB_PATH", data / "chat_history.db"))
        self.enterContext(patch.multiple(
            webui_store, CONFIG_PATH=data / "webui_config.json", ENV_PATH=data / ".env",
        ))
        self.enterContext(patch.object(token_tracker, "USAGE_DIR", data / "token_usage"))
        self.enterContext(patch.object(reminder_engine, "REMINDER_DB_PATH", data / "reminders.db"))
        self.enterContext(patch.object(time_utils, "now_local", return_value=_NOW))
        self.enterContext(patch.object(autonomy, "_last_explore_at", None))
        self.enterContext(patch.object(habitat, "read_host_vitals", return_value=dict(_VITALS)))
        self.enterContext(patch.object(weather_engine, "get_cached_weather", return_value=None))
        self.enterContext(patch.object(device_hub, "list_devices", return_value=[]))
        self.enterContext(patch.object(device_hub, "publish_event"))
        self.enterContext(patch.object(webui_api.process_manager, "add_log"))
        self.bus = EventBus()
        for module in (inner_mind, autonomy, webui_api.cyber_routes):
            self.enterContext(patch.object(module, "event_bus", self.bus))
        webui_store.save_config({
            "life": {"enabled": False},
            "memory": {"enabled": False},
            "weather": {"enabled": False},
        }, sync_env=False)
        self.persona = webui_store.get_active_persona()
        self.persona_id = self.persona["id"]
        db.init_db()
        db.set_user_returned(db.to_iso_utc(_NOW))
        chat_store.init_chat_db()

    def add_discovery(self, **fields):
        return inner_mind.add_discovery(
            self.persona_id, topic=_TOPIC, query=_QUERY, now=_NOW, **{**_DISCOVERY, **fields},
        )

    def mock_exploration(self, *, should_explore=True):
        plan = self.enterContext(patch.object(llm, "plan_cyber_curiosity", return_value={
            "should_explore": should_explore,
            "topic": _TOPIC,
            "query": f"  {_QUERY}  ",
            "why": "Nighttime navigation came up in chat.",
        }))
        search = self.enterContext(patch.object(pc_tools, "_tool_web_search", return_value={
            "results": [{
                "title": _DISCOVERY["title"],
                "url": _DISCOVERY["source_url"],
                "snippet": _DISCOVERY["summary"],
            }],
        }))
        summarize = self.enterContext(patch.object(
            llm, "summarize_cyber_discovery", return_value=_DISCOVERY,
        ))
        return plan, search, summarize


class InnerMindAndContextTests(_CyberTestCase):
    def test_stream_round_trips_metadata_and_lists_by_persona_newest_first(self):
        first = inner_mind.record_stream(self.persona_id, "observation", "Quiet room", now=_NOW)
        latest = inner_mind.record_stream(
            self.persona_id, "appraisal", "Felt understood", meta={"cues": ["thanks"]}, now=_NOW,
        )
        inner_mind.record_stream("other-persona", "observation", "Elsewhere", now=_NOW)

        self.assertEqual(latest["meta"], {"cues": ["thanks"]})
        self.assertEqual(inner_mind.list_stream(self.persona_id), [latest, first])
        self.assertEqual(inner_mind.list_stream(self.persona_id, limit=1), [latest])

    def test_mind_state_preserves_fields_and_rejects_unknown_fields(self):
        first = inner_mind.update_mind_state(
            self.persona_id, inner_feeling="  Calm  ", current_room="Reading room", now=_NOW,
        )
        self.assertEqual(first["inner_feeling"], "Calm")
        later = _NOW + timedelta(minutes=5)
        updated = inner_mind.update_mind_state(
            self.persona_id, attention_focus="The conversation", now=later,
        )
        self.assertEqual(updated["current_room"], "Reading room")
        self.assertEqual(updated["inner_feeling"], "Calm")
        self.assertEqual(updated["attention_focus"], "The conversation")
        self.assertEqual(updated["updated_at"], db.to_iso_utc(later))
        with self.assertRaisesRegex(ValueError, "unknown_field"):
            inner_mind.update_mind_state(
                self.persona_id, inner_feeling="Changed", unknown_field="invalid", now=later,
            )
        self.assertEqual(inner_mind.get_mind_state(self.persona_id), updated)

    def test_similar_impressions_merge_and_can_be_deleted(self):
        original = inner_mind.upsert_impression(self.persona_id, now=_NOW, **_IMPRESSION)
        revised = inner_mind.upsert_impression(
            self.persona_id,
            "The user enjoys reading about nocturnal animals.",
            category="preference", confidence=0.96, now=_NOW + timedelta(minutes=10),
        )
        self.assertEqual(revised["id"], original["id"])
        self.assertEqual(revised["created_at"], original["created_at"])
        self.assertEqual(revised["confidence"], 0.96)
        self.assertEqual(inner_mind.list_impressions(self.persona_id), [revised])
        self.assertTrue(inner_mind.delete_impression(revised["id"]))
        self.assertFalse(inner_mind.delete_impression(revised["id"]))
        self.assertEqual(inner_mind.list_impressions(self.persona_id), [])

    def test_impression_cap_keeps_highest_confidence_entries(self):
        lowest = inner_mind.upsert_impression(
            self.persona_id, "Rarely mentions sports", confidence=0.1, now=_NOW,
        )
        kept = []
        # Distinct repeated characters avoid fuzzy matches between fixture entries.
        for index in range(30):
            content = chr(ord("一") + index) * 12
            kept.append(inner_mind.upsert_impression(
                self.persona_id, content, confidence=0.9, now=_NOW,
            ))
        self.assertEqual(inner_mind.list_impressions(self.persona_id, limit=100), kept[::-1])
        self.assertFalse(inner_mind.delete_impression(lowest["id"]))

    def test_discoveries_can_be_filtered_after_sharing(self):
        first = self.add_discovery()
        latest = self.add_discovery(title="Twilight gardens")
        self.assertIs(first["shared"], False)
        self.assertEqual(
            inner_mind.list_discoveries(self.persona_id, only_unshared=True), [latest, first],
        )
        shared = inner_mind.mark_discovery_shared(latest["id"])
        self.assertEqual(shared, {**latest, "shared": True})
        self.assertEqual(inner_mind.list_discoveries(self.persona_id, only_unshared=True), [first])
        self.assertEqual(inner_mind.list_discoveries(self.persona_id), [shared, first])
        self.assertIsNone(inner_mind.mark_discovery_shared(0))

    def test_journal_persists_content_and_lists_latest_first(self):
        first = inner_mind.add_journal_entry(
            self.persona_id, title="Morning notes", content="The room was quiet.", mood="Calm",
        )
        latest = inner_mind.add_journal_entry(
            self.persona_id, title="Night notes", content="We watched the moon.", mood="Curious",
            now=_NOW + timedelta(days=1),
        )
        self.assertEqual(first["entry_date"], _NOW.date().isoformat())
        self.assertEqual(latest["entry_date"], (_NOW + timedelta(days=1)).date().isoformat())
        self.assertEqual(latest["content"], "We watched the moon.")
        self.assertEqual(latest["mood"], "Curious")
        self.assertEqual(inner_mind.list_journal(self.persona_id), [latest, first])
        self.assertEqual(inner_mind.list_journal(self.persona_id, limit=1), [latest])

    def test_chat_appraisal_persists_state_impression_stream_and_event(self):
        appraisal = {
            "inner_feeling": "Glad we talked",
            "user_subtext": "They wanted company",
            "attention_focus": "The next evening walk",
            "curiosity_seed": "Nighttime wildlife",
            "impression": _IMPRESSION,
        }
        subscriber = Mock()
        self.bus.subscribe("cyber_mind_updated", subscriber)
        with patch.object(llm, "appraise_cyber_exchange", return_value=appraisal) as appraise:
            state = inner_mind.appraise_chat_exchange(
                self.persona, "Tell me about moths", "Let's look for them tonight.", now=_NOW,
            )
        appraise.assert_called_once()
        self.assertEqual(appraise.call_args.kwargs["user_text"], "Tell me about moths")
        self.assertEqual(state, inner_mind.get_mind_state(self.persona_id))
        for key in ("inner_feeling", "user_subtext", "attention_focus", "curiosity_seed"):
            self.assertEqual(state[key], appraisal[key])
        impression, = inner_mind.list_impressions(self.persona_id)
        self.assertEqual({key: impression[key] for key in _IMPRESSION}, _IMPRESSION)
        entry, = inner_mind.list_stream(self.persona_id)
        self.assertEqual(entry["kind"], "appraisal")
        self.assertIn(appraisal["inner_feeling"], entry["text"])
        subscriber.assert_called_once()
        self.assertEqual(subscriber.call_args.args[0].payload, {"persona_id": self.persona_id})

    def test_chat_context_includes_habitat_inner_feeling_impression_and_unshared_discovery(self):
        feeling = "Glad to have company"
        active_window = {"process_name": "Code.exe", "scene": "coding"}
        inner_mind.update_mind_state(self.persona_id, inner_feeling=feeling, now=_NOW)
        inner_mind.upsert_impression(self.persona_id, now=_NOW, **_IMPRESSION)
        discovery = self.add_discovery()
        shared = self.add_discovery(title="Already discussed topic")
        inner_mind.mark_discovery_shared(shared["id"])

        direct = inner_mind.format_inner_mind_context(
            self.persona_id, active_window=active_window, now=_NOW,
        )
        assembled = context_assembler.assemble_chat_context(
            self.persona, "What are you thinking about?", [], db.get_user_state(), {},
            active_window=active_window, now=_NOW, allow_weather=False,
        )
        room = habitat.sense_cyber_habitat(now=_NOW, active_window=active_window)["room_name"]
        self.assertEqual(assembled["cyber_context"], direct)
        for text in (room, feeling, _IMPRESSION["content"], discovery["title"], discovery["summary"]):
            with self.subTest(text=text):
                self.assertIn(text, assembled["cyber_context"])
        self.assertNotIn(shared["title"], assembled["cyber_context"])


class AutonomyTests(_CyberTestCase):
    def test_exploration_persists_a_discovery_and_force_bypasses_cooldown(self):
        self.enterContext(patch.object(llm, "has_api_key", return_value=True))
        plan, search, summarize = self.mock_exploration()
        inner_mind.update_mind_state(self.persona_id, curiosity_seed="Moths", now=_NOW)

        result = autonomy.explore_cyber_world(self.persona, now=_NOW)
        self.assertTrue(result["ok"], result)
        discovery = result["discovery"]
        self.assertEqual({key: discovery[key] for key in _DISCOVERY}, _DISCOVERY)
        self.assertEqual((discovery["topic"], discovery["query"]), (_TOPIC, _QUERY))
        self.assertIs(discovery["shared"], False)
        self.assertEqual(inner_mind.list_discoveries(self.persona_id), [discovery])
        self.assertEqual(inner_mind.get_mind_state(self.persona_id)["curiosity_seed"], "")
        stream_entry, = inner_mind.list_stream(self.persona_id)
        self.assertEqual(stream_entry["kind"], "discovery")
        self.assertEqual(stream_entry["meta"], {"discovery_id": discovery["id"]})
        self.assertEqual(self.bus.recent(kind="cyber_discovery")[0]["payload"], {"discovery": discovery})
        search.assert_called_once_with({"query": _QUERY, "max_results": 4}, {})
        self.assertEqual(summarize.call_args.kwargs["search_results"], search.return_value["results"])

        later = _NOW + timedelta(minutes=1)
        cooldown = {"ok": False, "reason": "cooldown"}
        self.assertEqual(autonomy.explore_cyber_world(self.persona, now=later), cooldown)
        with patch.object(autonomy, "_last_explore_at", None):
            self.assertEqual(autonomy.explore_cyber_world(self.persona, now=later), cooldown)
        self.assertEqual(inner_mind.list_discoveries(self.persona_id), [discovery])
        for mock in (plan, search, summarize):
            mock.assert_called_once()

        forced = autonomy.explore_cyber_world(self.persona, now=later, force=True)
        self.assertTrue(forced["ok"], forced)
        self.assertNotEqual(forced["discovery"]["id"], discovery["id"])
        self.assertEqual(inner_mind.list_discoveries(self.persona_id), [forced["discovery"], discovery])

    def test_daily_reflection_persists_journal_and_impression_once_per_day(self):
        self.enterContext(patch.object(llm, "has_api_key", return_value=True))
        reflect = self.enterContext(patch.object(
            llm, "generate_cyber_reflection", return_value=_REFLECTION,
        ))
        original = inner_mind.upsert_impression(
            self.persona_id, _IMPRESSION["content"], category="preference", confidence=0.6, now=_NOW,
        )
        timestamp = _NOW.strftime("%Y-%m-%d %H:%M:%S")
        with closing(sqlite3.connect(chat_store.CHAT_DB_PATH)) as conn, conn:
            conn.executemany(
                "INSERT INTO chat_messages (role, content, created_at) VALUES (?, ?, ?)",
                [("user", "I saw a moth today.", timestamp),
                 ("assistant", "What did it look like?", timestamp)],
            )

        result = autonomy.run_daily_reflection(self.persona, now=_NOW)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["impressions_added"], 1)
        entry = result["entry"]
        self.assertEqual(entry["entry_date"], _NOW.date().isoformat())
        self.assertEqual(entry["title"], _REFLECTION["title"])
        self.assertEqual(entry["content"], _REFLECTION["journal"])
        self.assertEqual(entry["mood"], _REFLECTION["mood"])
        impression, = inner_mind.list_impressions(self.persona_id)
        self.assertEqual(impression["id"], original["id"])
        self.assertEqual(impression["confidence"], _IMPRESSION["confidence"])

        skipped = autonomy.run_daily_reflection(
            self.persona, now=_NOW + timedelta(hours=2), force=False,
        )
        self.assertEqual(skipped, {"ok": False, "reason": "already_reflected"})
        reflect.assert_called_once()
        self.assertEqual(inner_mind.list_journal(self.persona_id), [entry])
        stream_entry, = inner_mind.list_stream(self.persona_id)
        self.assertEqual(stream_entry["kind"], "reflection")
        self.assertEqual(stream_entry["meta"], {"entry_id": entry["id"]})


class CyberApiAndProactiveTests(_CyberTestCase):
    def make_client(self):
        app = FastAPI()
        app.include_router(webui_api.router)
        return self.enterContext(TestClient(app))

    def response_json(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_cyber_routes_read_and_manage_persisted_state(self):
        client = self.make_client()
        feeling = "Quietly curious"
        inner_mind.update_mind_state(self.persona_id, inner_feeling=feeling, now=_NOW)
        stream_entry = inner_mind.record_stream(self.persona_id, "observation", feeling, now=_NOW)
        impression = inner_mind.upsert_impression(self.persona_id, now=_NOW, **_IMPRESSION)
        discovery = self.add_discovery()
        entry = inner_mind.add_journal_entry(
            self.persona_id, title="Notes", content="A quiet day.", now=_NOW,
        )
        event = self.bus.publish("cyber_discovery", {"discovery": discovery})

        state = self.response_json(client.get("/api/cyber/state"))
        self.assertTrue(state["ok"])
        self.assertEqual(state["persona_id"], self.persona_id)
        self.assertEqual(state["mind_state"]["inner_feeling"], feeling)
        self.assertEqual(state["unshared_discoveries_count"], 1)
        stream = self.response_json(client.get("/api/cyber/stream"))
        self.assertEqual(stream["stream"], [stream_entry])
        self.assertEqual(stream["events"], [event.to_dict()])
        status = self.response_json(client.get("/api/status"))["cyber"]
        self.assertEqual(status["room_id"], state["habitat"]["room_id"])
        self.assertEqual(status["inner_feeling"], feeling)
        self.assertEqual(status["unshared_discoveries_count"], 1)
        self.assertEqual(status["impressions_count"], 1)

        discoveries_url = "/api/cyber/discoveries"
        unshared = {"only_unshared": "true"}
        self.assertEqual(
            self.response_json(client.get(discoveries_url, params=unshared))["discoveries"],
            [discovery],
        )
        response = client.post(f"{discoveries_url}/{discovery['id']}/share")
        shared = {**discovery, "shared": True}
        self.assertEqual(self.response_json(response)["discovery"], shared)
        self.assertEqual(self.response_json(client.get(discoveries_url))["discoveries"], [shared])
        self.assertEqual(
            self.response_json(client.get(discoveries_url, params=unshared))["discoveries"], [],
        )
        self.assertEqual(client.post(f"{discoveries_url}/0/share").status_code, 404)

        impressions_url = "/api/cyber/impressions"
        self.assertEqual(self.response_json(client.get(impressions_url))["impressions"], [impression])
        item_url = f"{impressions_url}/{impression['id']}"
        self.assertEqual(self.response_json(client.delete(item_url)), {"ok": True})
        self.assertEqual(self.response_json(client.get(impressions_url))["impressions"], [])
        self.assertEqual(client.delete(item_url).status_code, 404)
        self.assertEqual(self.response_json(client.get("/api/cyber/journal"))["journal"], [entry])

    def test_explore_and_reflect_routes_run_forced_operations(self):
        client = self.make_client()
        has_key = self.enterContext(patch.object(llm, "has_api_key", return_value=False))
        plan, search, summarize = self.mock_exploration(should_explore=False)
        reflect = self.enterContext(patch.object(
            llm, "generate_cyber_reflection", return_value=_REFLECTION,
        ))

        for endpoint in ("/api/cyber/explore", "/api/cyber/reflect"):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(client.post(endpoint).status_code, 400)
        plan.assert_not_called()
        reflect.assert_not_called()

        has_key.return_value = True
        explored = self.response_json(client.post("/api/cyber/explore"))
        self.assertTrue(explored["ok"], explored)
        self.assertEqual(explored["discovery"]["title"], _DISCOVERY["title"])
        self.assertEqual(inner_mind.list_discoveries(self.persona_id), [explored["discovery"]])
        reflected = self.response_json(client.post("/api/cyber/reflect"))
        self.assertTrue(reflected["ok"], reflected)
        self.assertEqual(reflected["entry"]["title"], _REFLECTION["title"])
        self.assertEqual(inner_mind.list_journal(self.persona_id), [reflected["entry"]])
        for mock in (plan, search, summarize, reflect):
            mock.assert_called_once()

    def test_proactive_discovery_is_marked_shared_only_when_model_speaks(self):
        config = webui_store.load_config()
        config["proactive"].update(
            enabled=True, use_vision=False, min_cooldown_sec=300, dwell_sec=5,
            triggers={
                "returned_pc": False,
                "activity_shift": False,
                "deep_focus": False,
                "scene_interest": False,
                "daily_ritual": False,
                "memory_followup": False,
                "idle_impulse": False,
                "cyber_discovery": True,
            },
        )
        config["probe"]["screen_watch"]["sleep_mode"] = False
        webui_store.save_config(config, sync_env=False)
        self.enterContext(patch.object(llm, "has_api_key", return_value=True))
        self.enterContext(patch.object(webui_api.screen_watcher, "get_status", return_value={
            "global_cooldown_remaining_sec": 0,
            "last_observation": {},
        }))
        clock = SimpleNamespace(seconds=1000.0)
        self.enterContext(patch.object(
            proactive_engine, "time", SimpleNamespace(monotonic=lambda: clock.seconds),
        ))
        engine = proactive_engine.ProactiveEngine()
        engine.on_heartbeat("Code.exe", "habitat.py")
        clock.seconds += 600
        mark_shared = self.enterContext(patch.object(
            inner_mind, "mark_discovery_shared", wraps=inner_mind.mark_discovery_shared,
        ))
        message = "I found something about how moths navigate."
        generate = self.enterContext(patch.object(llm, "generate_proactive_chime", side_effect=[
            {"should_speak": False, "topic_tag": "moths", "message": ""},
            {"should_speak": True, "topic_tag": "moths", "message": message},
        ]))

        self.assertEqual(engine.evaluate_and_chime()["reason"], "dwell")
        generate.assert_not_called()
        discovery = self.add_discovery()
        skipped = engine.evaluate_and_chime()
        self.assertEqual(skipped["reason"], "model_skip", skipped)
        self.assertEqual(skipped["trigger"], "cyber_discovery")
        mark_shared.assert_not_called()
        self.assertEqual(inner_mind.list_discoveries(self.persona_id, only_unshared=True), [discovery])
        self.assertEqual(chat_store.get_recent_messages(), [])

        clock.seconds += webui_store.get_proactive_config()["min_cooldown_sec"]
        spoken = engine.evaluate_and_chime()
        self.assertTrue(spoken["ok"], spoken)
        self.assertEqual(spoken["trigger"], "cyber_discovery")
        self.assertEqual(spoken["text"], message)
        self.assertEqual(generate.call_count, 2)
        for call in generate.call_args_list:
            self.assertEqual(call.kwargs["trigger_reason"], "cyber_discovery")
            self.assertIn(discovery["title"], call.kwargs["activity_summary"])
        mark_shared.assert_called_once_with(discovery["id"])
        self.assertEqual(inner_mind.list_discoveries(self.persona_id, only_unshared=True), [])
        saved, = chat_store.get_recent_messages()
        self.assertEqual(saved["content"], message)
        self.assertEqual(saved["meta"]["trigger"], "cyber_discovery")
