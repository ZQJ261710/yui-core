"""Decide when a chat reply should also be spoken."""

import random
import re
import threading
import time
from typing import Any

from brain.companion_fx import extract_action_tag


SMART_VOICE_DEFAULTS = {
    "enabled": True,
    "mirror_voice_input": True,
    "explicit_trigger": True,
    "emotion_trigger": True,
    "random_probability": 0.16,
    "emotion_probability": 0.45,
    "cooldown_seconds": 240,
    "min_chars": 4,
    "max_chars": 68,
    "dual_output": True,
}

VOICE_REQUEST_KEYWORDS = (
    "发语音", "发条语音", "发个语音", "用语音", "语音说", "语音回",
    "念给我听", "说给我听", "听你声音", "听听你的声音", "开口说", "读给我听",
)

_VOICE_SOURCES = {"ptt", "voice", "mobile_voice", "live2d_voice"}
_STAR_ACTION = re.compile(r"(?<!\*)\*(?!\*)[^*\r\n]*\*(?!\*)")
_PARENTHESES = re.compile(r"\([^()（）]*\)|（[^()（）]*）")
_MARKDOWN_EMPHASIS = re.compile(r"\*{2,}|_{2,}|`+")
_UNSUITABLE_CONTENT = re.compile(
    r"```|https?://|www\.|b23\.tv|(?<![a-z0-9])BV[a-z0-9]{10,12}(?![a-z0-9])|[a-z]:\\",
    re.IGNORECASE | re.ASCII,
)
_MARKDOWN_LINE = re.compile(r"^\s*(?:[-+*]|[0-9]+[.)])\s+\S|\S.*\|.*\S")
_HIGH_EMOTION = re.compile(
    r"生气|小脾气|委屈|害羞|开心|激动|撒娇|安慰|晚安|犯困|想你|"
    r"(?<![a-z])(?:angry|shy|happy|affectionate|sulky|sleep(?:y|ing)?|excited|tsundere)(?![a-z])",
    re.IGNORECASE,
)
_EMOTIONAL_REPLY_HINTS = ("晚安", "早安", "抱抱", "哼", "才没有", "mua", "我想你")

_LAST_SPONTANEOUS_VOICE_TS: dict[str, float] = {}
_COOLDOWN_LOCK = threading.Lock()


def clean_text_for_voice(text: str) -> str:
    """Remove stage directions and markdown delimiters, and collapse whitespace."""
    text, _ = extract_action_tag(text)
    text = _STAR_ACTION.sub("", text)
    while _PARENTHESES.search(text):
        text = _PARENTHESES.sub("", text)
    return " ".join(_MARKDOWN_EMPHASIS.sub("", text).split())


def has_explicit_voice_request(user_text: str) -> bool:
    """Check whether the user directly asked for a spoken reply."""
    return any(keyword in user_text for keyword in VOICE_REQUEST_KEYWORDS)


def is_unsuitable_for_spontaneous_voice(reply_text: str) -> bool:
    """Identify code, links, paths, and large markdown lists or tables."""
    if _UNSUITABLE_CONTENT.search(reply_text):
        return True
    return sum(bool(_MARKDOWN_LINE.search(line)) for line in reply_text.splitlines()) >= 3


def is_high_emotion_moment(emotion_label: str = "", action: str = "", reply_text: str = "") -> bool:
    """Look for strong emotion in the mood label, action, or reply wording."""
    if _HIGH_EMOTION.search(emotion_label) or _HIGH_EMOTION.search(action):
        return True
    reply_text = reply_text.casefold()
    return any(hint in reply_text for hint in _EMOTIONAL_REPLY_HINTS)


def reset_cooldowns() -> None:
    """Clear the recorded spontaneous voice timestamps."""
    with _COOLDOWN_LOCK:
        _LAST_SPONTANEOUS_VOICE_TS.clear()


def decide_voice_reply(
    *,
    user_text: str = "",
    reply_text: str = "",
    source: str = "webui",
    input_is_voice: bool = False,
    emotion_label: str = "",
    action: str = "",
    config: dict[str, Any] | None = None,
    session_key: str | None = None,
    now: float | None = None,
    rng: Any | None = None,
) -> dict[str, Any]:
    """Choose whether to speak and report the decision alongside the cleaned text."""
    cfg = {**SMART_VOICE_DEFAULTS, **(config or {})}
    spoken_text = clean_text_for_voice(reply_text)
    dual_output = bool(cfg["dual_output"])

    def decision(should_speak: bool, reason: str) -> dict[str, Any]:
        return {
            "should_speak": should_speak,
            "reason": reason,
            "spoken_text": spoken_text,
            "dual_output": dual_output,
        }

    if not spoken_text:
        return decision(False, "empty")
    if cfg["mirror_voice_input"] and (input_is_voice or source in _VOICE_SOURCES):
        return decision(True, "voice_mirror")
    if not cfg["enabled"]:
        return decision(False, "disabled")
    if cfg["explicit_trigger"] and has_explicit_voice_request(user_text):
        return decision(True, "explicit_request")
    if is_unsuitable_for_spontaneous_voice(reply_text):
        return decision(False, "unsuitable_content")
    if not cfg["min_chars"] <= len(spoken_text) <= cfg["max_chars"]:
        return decision(False, "length_out_of_range")

    key = session_key or source
    current_ts = time.time() if now is None else now
    cooldown = cfg["cooldown_seconds"]
    with _COOLDOWN_LOCK:
        last_ts = _LAST_SPONTANEOUS_VOICE_TS.get(key)
        if cooldown > 0 and last_ts is not None and current_ts - last_ts < cooldown:
            return decision(False, "cooldown")

        high_emotion = cfg["emotion_trigger"] and is_high_emotion_moment(emotion_label, action, reply_text)
        probability = cfg["emotion_probability"] if high_emotion else cfg["random_probability"]
        roll = rng() if callable(rng) else random.random()
        if roll < probability:
            _LAST_SPONTANEOUS_VOICE_TS[key] = current_ts
            return decision(True, "emotion_chime" if high_emotion else "random_short")
        return decision(False, "probability_skip")
