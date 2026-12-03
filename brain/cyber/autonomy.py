"""Coordinate the companion's exploration and daily reflection."""

import asyncio
from datetime import datetime
from threading import Lock, Thread
from typing import Any

from brain import activity_digest, chat_store, db, device_hub, pc_tools, time_utils, webui_store
from brain.cyber import habitat, inner_mind
from brain.cyber.event_bus import event_bus
from brain.process_manager import process_manager

_EXPLORE_COOLDOWN_SECONDS = 2700.0
_SUBSTANTIAL_DAY_MESSAGES = 6
_explore_lock = Lock()
_last_explore_at: datetime | None = None
_reflection_lock = Lock()


def _active_memories(persona_id: str, now: datetime) -> list[dict[str, Any]]:
    from brain import memory_engine

    config = webui_store.get_memory_config()
    if not config["enabled"]:
        return []
    return memory_engine.list_memories(
        persona_id, status="active", share_across_personas=config["share_across_personas"], now=now
    )[:15]


def _within_explore_cooldown(timestamp: datetime | None, now: datetime) -> bool:
    if timestamp is None:
        return False
    elapsed = now.timestamp() - timestamp.timestamp()
    return 0 <= elapsed < _EXPLORE_COOLDOWN_SECONDS


def _count_today(messages: list[dict[str, Any]], now: datetime) -> int:
    return sum(
        stamp.date() == now.date()
        for message in messages
        if (stamp := time_utils.parse_local_str(message.get("created_at"))) is not None
    )


def explore_cyber_world(
    persona: dict[str, Any] | None = None, *, force: bool = False, now: datetime | None = None
) -> dict[str, Any]:
    """Follow a curiosity plan and save a discovery from web search."""
    from brain import llm

    global _last_explore_at
    now = now or time_utils.now_local()
    persona = persona or webui_store.get_active_persona()
    persona_id = persona["id"]
    if not llm.has_api_key():
        return {"ok": False, "reason": "no_api_key"}

    with _explore_lock:
        if not force and _within_explore_cooldown(_last_explore_at, now):
            return {"ok": False, "reason": "cooldown"}
        recent_discoveries = inner_mind.list_discoveries(persona_id, limit=8)
        if not force and recent_discoveries:
            latest = time_utils.parse_local_str(recent_discoveries[0].get("created_at"))
            if _within_explore_cooldown(latest, now):
                return {"ok": False, "reason": "cooldown"}

        plan = llm.plan_cyber_curiosity(
            persona=persona,
            mind_state=inner_mind.get_mind_state(persona_id, now=now),
            recent_chat=chat_store.get_recent_messages(limit=12),
            memories=_active_memories(persona_id, now),
            activity_summary=activity_digest.format_activity_digest(db.get_recent_activities(minutes=60)),
            recent_topics=[discovery["topic"] for discovery in recent_discoveries],
            now=now,
        )
        query = (plan.get("query") or "").strip()
        if not query or (not plan.get("should_explore") and not force):
            return {"ok": False, "reason": "no_curiosity"}

        topic = plan.get("topic") or query
        _last_explore_at = now
        search_out = pc_tools._tool_web_search({"query": query, "max_results": 4}, {})
        results = search_out.get("results") or []
        if not results:
            inner_mind.record_stream(
                persona_id, "explore_empty", f"没有找到关于《{topic}》的搜索结果",
                meta={"query": query}, now=now,
            )
            return {"ok": False, "reason": "no_results"}

        distilled = llm.summarize_cyber_discovery(
            persona=persona, topic=topic, query=query, why=plan.get("why") or "",
            search_results=results, now=now,
        )
        discovery = inner_mind.add_discovery(
            persona_id, topic=topic, query=query, title=distilled["title"],
            summary=distilled["summary"], source_url=distilled.get("source_url") or "",
            thought=distilled.get("thought") or "", now=now,
        )
        inner_mind.update_mind_state(persona_id, curiosity_seed="", now=now)
        inner_mind.record_stream(
            persona_id, "discovery", f"在赛博世界发现了《{discovery['title']}》",
            meta={"discovery_id": discovery["id"]}, now=now,
        )

    payload = {"discovery": discovery}
    event_bus.publish("cyber_discovery", payload)
    device_hub.publish_event("cyber_discovery", payload)
    process_manager.add_log("brain", f"[CYBER EXPLORE] {discovery['title']}")
    return {"ok": True, "discovery": discovery}


def run_daily_reflection(
    persona: dict[str, Any] | None = None, *, force: bool = False, now: datetime | None = None
) -> dict[str, Any]:
    """Write a journal entry and save impressions from recent context."""
    from brain import llm

    now = now or time_utils.now_local()
    persona = persona or webui_store.get_active_persona()
    persona_id = persona["id"]
    if not llm.has_api_key():
        return {"ok": False, "reason": "no_api_key"}
    today_str = now.date().isoformat()

    with _reflection_lock:
        if not force and any(
            entry["entry_date"] == today_str for entry in inner_mind.list_journal(persona_id, limit=5)
        ):
            return {"ok": False, "reason": "already_reflected"}
        recent_chat = chat_store.get_recent_messages(limit=24)
        if not force and _count_today(recent_chat, now) < 2:
            return {"ok": False, "reason": "not_enough_context"}

        reflected = llm.generate_cyber_reflection(
            persona=persona,
            recent_chat=recent_chat,
            discoveries=inner_mind.list_discoveries(persona_id, limit=6),
            memories=_active_memories(persona_id, now),
            impressions=inner_mind.list_impressions(persona_id, limit=12),
            habitat=habitat.sense_cyber_habitat(now=now),
            now=now,
        )
        entry = inner_mind.add_journal_entry(
            persona_id, title=reflected["title"], content=reflected["journal"],
            mood=reflected.get("mood") or "", entry_date=today_str, now=now,
        )

        impressions_added = 0
        for impression in reflected.get("new_impressions") or []:
            if not isinstance(impression, dict):
                continue
            content = impression.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            try:
                confidence = float(impression.get("confidence", 0.75))
            except (TypeError, ValueError, OverflowError):
                confidence = 0.75
            inner_mind.upsert_impression(
                persona_id, content.strip(), category=str(impression.get("category") or "habit"),
                confidence=confidence if 0 <= confidence <= 1 else 0.75, now=now,
            )
            impressions_added += 1
            if impressions_added == 2:
                break

        inner_mind.record_stream(
            persona_id, "reflection", f"写下了今天的日记《{entry['title']}》",
            meta={"entry_id": entry["id"]}, now=now,
        )

    payload = {"entry": entry}
    event_bus.publish("cyber_reflection", payload)
    device_hub.publish_event("cyber_reflection", payload)
    process_manager.add_log("brain", f"[CYBER REFLECT] {entry['title']}")
    return {"ok": True, "entry": entry, "impressions_added": impressions_added}


class CyberLifeCoordinator:
    """Update habitat and schedule the companion's background activities."""

    def __init__(self) -> None:
        self._foreground_lock = Lock()
        self._foreground: dict[str, str] = {}
        self._departure_lock = Lock()

    def set_foreground_window(self, process_name: str, window_title: str) -> None:
        """Store the foreground window and its scene for habitat sensing."""
        from brain import screen_watcher

        scene = screen_watcher.classify_scene(process_name, window_title)
        with self._foreground_lock:
            self._foreground = {"process_name": process_name, "window_title": window_title, "scene": scene}

    def tick_once(self, *, now: datetime | None = None) -> dict[str, Any]:
        """Refresh habitat and run the activities due this tick."""
        from brain import life_engine, memory_engine

        now = now or time_utils.now_local()
        persona = webui_store.get_active_persona()
        with self._foreground_lock:
            foreground = self._foreground.copy()
        snap = habitat.sense_cyber_habitat(now=now, active_window=foreground)
        inner_mind.update_mind_state(persona["id"], current_room=snap["room_name"], now=now)
        recent_chat = chat_store.get_recent_messages(limit=12)
        user_state = db.get_user_state()
        life_engine.ensure_life_up_to_date(False, recent_chat, user_state)
        maintenance = memory_engine.run_lifecycle_maintenance()

        summary: dict[str, Any] = {"room": snap["room_name"], "memory_maintenance": maintenance}
        if webui_store.get_screen_watch_config()["sleep_mode"]:
            summary["explore"] = {"ok": False, "reason": "sleep_mode"}
        else:
            try:
                summary["explore"] = explore_cyber_world(persona, force=False, now=now)
            except Exception as exc:
                process_manager.add_log("brain", f"[CYBER EXPLORE] {exc}")
                summary["explore"] = {"ok": False, "reason": "error"}
        if now.hour >= 22 or now.hour < 4:
            try:
                summary["reflection"] = run_daily_reflection(persona, force=False, now=now)
            except Exception as exc:
                process_manager.add_log("brain", f"[CYBER REFLECT] {exc}")
                summary["reflection"] = {"ok": False, "reason": "error"}
        return summary

    async def run_forever(self, interval_seconds: float = 300.0) -> None:
        """Run periodic ticks off the event loop."""
        await asyncio.sleep(3.0)
        while True:
            try:
                await asyncio.to_thread(self.tick_once)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                process_manager.add_log("brain", f"[CYBER TICK] {exc}")
            await asyncio.sleep(interval_seconds)

    def trigger_on_user_left_async(self) -> None:
        """Start at most one departure-triggered reflection worker."""
        if not self._departure_lock.acquire(blocking=False):
            return

        try:
            Thread(target=self._reflect_on_departure, name="cyber-departure", daemon=True).start()
        except Exception:
            self._departure_lock.release()
            raise

    def _reflect_on_departure(self) -> None:
        try:
            now = time_utils.now_local()
            if 4 <= now.hour < 18:
                recent_chat = chat_store.get_recent_messages(limit=24)
                if _count_today(recent_chat, now) < _SUBSTANTIAL_DAY_MESSAGES:
                    return
            run_daily_reflection(force=False, now=now)
        except Exception as exc:
            process_manager.add_log("brain", f"[CYBER REFLECT] {exc}")
        finally:
            self._departure_lock.release()


cyber_coordinator = CyberLifeCoordinator()
