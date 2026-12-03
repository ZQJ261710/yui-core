"""Assemble shared prompt context for chat, greetings, and proactive replies."""

from collections.abc import Callable
from datetime import datetime
from typing import Any

from brain import (
    bond_engine,
    emotion_engine,
    life_engine,
    memory_engine,
    time_utils,
    weather_engine,
    webui_store,
)
from brain.cyber import inner_mind


def _optional_block(build: Callable[[], str]) -> str:
    try:
        return build()
    except Exception:
        return ""


def _recall_memory_block(persona_id: str, query: str, now_loc: datetime) -> str:
    """Recall memories using the current console settings."""
    config = webui_store.get_memory_config()
    if not config["enabled"]:
        return ""
    recalled = memory_engine.recall_memories(
        query=query,
        persona_id=persona_id,
        top_k=config["recall_top_k"],
        share_across_personas=config["share_across_personas"],
        include_core=True,
        reinforce=True,
        now=now_loc,
    )
    return memory_engine.format_memory_context_block(recalled, now_loc)


def _weather_block() -> str:
    """Read and format weather if enabled and available."""
    try:
        config = webui_store.get_weather_config()
        if not config["enabled"]:
            return ""
        weather = weather_engine.get_weather(city=config["city"], auto_ip=config["auto_ip"])
        return weather_engine.format_weather_context_block(weather)
    except Exception:
        return ""


def _life_block(history: list[dict[str, Any]], state: dict[str, Any], now_loc: datetime) -> str:
    life_state, life_events = life_engine.ensure_life_up_to_date(False, history[-8:], state)
    return life_engine.format_life_context_block(life_state, life_events, now_loc)


def _empathy_block(user_text: str, emotion_state: dict[str, Any], now_loc: datetime) -> str:
    mood = emotion_engine.detect_user_mood(user_text, now=now_loc)
    return emotion_engine.format_user_empathy_block(mood, emotion_state, now=now_loc)


def _local_now(now: datetime | None) -> datetime:
    if now is None:
        return time_utils.now_local()
    return now.astimezone() if now.tzinfo is None else now


def _assemble_context(
    persona_id: str,
    query: str,
    history: list[dict[str, Any]],
    state: dict[str, Any],
    emotion_state: dict[str, Any],
    *,
    now_loc: datetime,
    latest_mem: dict[str, Any] | None = None,
    active_window: dict[str, str] | None = None,
) -> dict[str, str]:
    last_message = history[-1] if history else None
    return {
        "time_context": _optional_block(
            lambda: time_utils.build_time_awareness_block(now_loc, state, last_message, latest_mem),
        ),
        "life_context": _optional_block(lambda: _life_block(history, state, now_loc)),
        "memory_context": _optional_block(lambda: _recall_memory_block(persona_id, query, now_loc)),
        "emotion_context": _optional_block(
            lambda: emotion_engine.format_emotion_context_block(emotion_state, now_loc),
        ),
        "bond_context": _optional_block(
            lambda: bond_engine.format_bond_context_block(persona_id, now=now_loc),
        ),
        "cyber_context": _optional_block(
            lambda: inner_mind.format_inner_mind_context(
                persona_id, active_window=active_window, now=now_loc,
            ),
        ),
    }


def assemble_chat_context(
    persona: dict[str, Any],
    user_text: str,
    history: list[dict[str, Any]],
    state: dict[str, Any],
    emotion_state: dict[str, Any],
    *,
    recent_logs: list[dict[str, Any]] | None = None,
    latest_mem: dict[str, Any] | None = None,
    allow_weather: bool = True,
    active_window: dict[str, str] | None = None,
    now: datetime | None = None,
) -> dict[str, str]:
    """Build chat context blocks. Recent logs are passed separately to the prompt."""
    now_loc = _local_now(now)
    query = user_text
    if len(user_text) < 12:
        previous = next(
            (
                message["content"]
                for message in reversed(history)
                if message.get("role") == "user" and message.get("content")
            ),
            "",
        )
        if previous:
            query = f"{previous} {user_text}"
    weather_context = _weather_block() if allow_weather else ""
    context = _assemble_context(
        persona["id"], query, history, state, emotion_state,
        now_loc=now_loc, latest_mem=latest_mem, active_window=active_window,
    )
    context["weather_context"] = weather_context
    context["empathy_context"] = _optional_block(lambda: _empathy_block(user_text, emotion_state, now_loc))
    return context


def assemble_greeting_context(
    persona: dict[str, Any],
    summary: str | None,
    history: list[dict[str, Any]],
    state: dict[str, Any],
    emotion_state: dict[str, Any],
    channel_name: str,
    *,
    now: datetime | None = None,
) -> dict[str, str]:
    """Build greeting context using the activity summary and recent conversation."""
    query_parts = [summary or "", channel_name]
    query_parts.extend(str(message["content"]) for message in history[-2:] if message.get("content"))
    return _assemble_context(
        persona["id"], " ".join(query_parts), history, state, emotion_state,
        now_loc=_local_now(now), latest_mem={"content": summary} if summary else None,
    )


def assemble_proactive_context(
    persona: dict[str, Any],
    current_title: str,
    recent_activity: str,
    activity_summary: str,
    history: list[dict[str, Any]],
    state: dict[str, Any],
    emotion_state: dict[str, Any],
    *,
    active_window: dict[str, str] | None = None,
    now: datetime | None = None,
) -> dict[str, str]:
    """Build proactive context using the current window and recent activity."""
    query = f"{current_title} {recent_activity or activity_summary}"
    return _assemble_context(
        persona["id"], query, history, state, emotion_state, now_loc=_local_now(now),
        latest_mem={"content": activity_summary} if activity_summary else None,
        active_window=active_window,
    )
