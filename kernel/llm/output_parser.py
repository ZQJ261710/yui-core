"""Structured output parser stripping [动作:...] and DSML tags cleanly in sync and SSE modes."""

from __future__ import annotations

import re
from typing import Optional

from kernel.llm.dsml import contains_dsml, strip_dsml_markup
from kernel.schemas import ActionEnum

_ACTION_ALIASES: dict[ActionEnum, tuple[str, ...]] = {
    ActionEnum.HAPPY: ("happy", "开心", "高兴", "笑", "joy", "smile"),
    ActionEnum.ANGRY: ("angry", "生气", "怒", "气", "mad", "rage"),
    ActionEnum.TSUNDERE: ("tsundere", "傲娇", "哼", "嘟嘴", "pout"),
    ActionEnum.SLEEPY: ("sleepy", "犯困", "困", "累", "打哈欠", "tired", "yawn"),
    ActionEnum.SHY: ("shy", "害羞", "脸红", "blush"),
    ActionEnum.SAD: ("sad", "委屈", "低落", "难过", "unhappy"),
    ActionEnum.SURPRISED: ("surprised", "惊讶", "震惊", "surprise", "shocked"),
    ActionEnum.THINKING: ("thinking", "思考", "歪头", "think", "ponder"),
    ActionEnum.SLEEP: ("sleep", "睡觉", "睡着", "asleep", "sleeping"),
    ActionEnum.NEUTRAL: ("neutral", "平静", "正常", "calm"),
}

_ACTION_BY_ALIAS: dict[str, ActionEnum] = {
    alias.casefold(): action
    for action, aliases in _ACTION_ALIASES.items()
    for alias in aliases
}

_ACTION_TAG_RE = re.compile(
    r"\[\s*动作\s*[:：]\s*([^\[\]【】\r\n]*)\]"
    r"|【\s*动作\s*[:：]\s*([^\[\]【】\r\n]*)】"
)

_EMOTION_TO_ACTION: dict[str, ActionEnum] = {
    "正在生气": ActionEnum.ANGRY,
    "生气": ActionEnum.ANGRY,
    "有点小脾气": ActionEnum.TSUNDERE,
    "微愠": ActionEnum.TSUNDERE,
    "犯困迷糊": ActionEnum.SLEEPY,
    "微困": ActionEnum.SLEEPY,
    "安眠": ActionEnum.SLEEP,
    "有点想你": ActionEnum.SAD,
    "很开心": ActionEnum.HAPPY,
    "轻快": ActionEnum.HAPPY,
    "有点低落": ActionEnum.SAD,
    "低落": ActionEnum.SAD,
    "平和": ActionEnum.NEUTRAL,
    "平静": ActionEnum.NEUTRAL,
}

_MAX_ACTION_BUF = 32


def normalize_action_alias(raw: str) -> Optional[ActionEnum]:
    """Map an English or Chinese action alias to ActionEnum, or None if unknown."""
    key = (raw or "").strip().casefold()
    return _ACTION_BY_ALIAS.get(key)


def infer_action_from_emotion(emotion_label: str) -> ActionEnum:
    """Infer fallback ActionEnum from current Chinese emotion label."""
    return _EMOTION_TO_ACTION.get((emotion_label or "").strip(), ActionEnum.NEUTRAL)


def extract_action_tag(text: str) -> tuple[str, Optional[ActionEnum]]:
    """Strip all [动作:...] / 【动作:...】 tags and return (clean_text, parsed_action)."""
    detected: Optional[ActionEnum] = None

    def _replace(match: re.Match[str]) -> str:
        nonlocal detected
        val = match[1] if match[1] is not None else match[2]
        if detected is None:
            detected = normalize_action_alias(val)
        return ""

    cleaned = _ACTION_TAG_RE.sub(_replace, text or "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n(?:[^\S\n]*\n)+", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip(), detected


def parse_structured_output(
    raw_text: str, *, fallback_emotion_label: str = ""
) -> tuple[str, ActionEnum]:
    """Strip DSML and action tags, returning (clean_reply, ActionEnum)."""
    text = strip_dsml_markup(raw_text) if contains_dsml(raw_text) else (raw_text or "").strip()
    clean_reply, explicit_action = extract_action_tag(text)
    action = explicit_action or infer_action_from_emotion(fallback_emotion_label)
    return clean_reply, action


def _could_be_action_tag_prefix(buf: str) -> bool:
    """Return True if buf (starting with '[' or '【') could still become '[动作:...]'."""
    if not buf or buf[0] not in "[【":
        return False
    inner = buf[1:].lstrip()
    if not inner:
        return True
    if len(inner) == 1:
        return inner == "动"
    if len(inner) == 2:
        return inner == "动作"
    if not inner.startswith("动作"):
        return False
    rest = inner[2:].lstrip()
    if not rest:
        return True
    if rest[0] not in ":：":
        return False
    return "\n" not in rest and "\r" not in rest and len(buf) <= _MAX_ACTION_BUF


def _could_be_dsml_prefix(buf: str) -> bool:
    """Return True if buf (starting with '<') could be a DeepSeek DSML tag."""
    if not buf or buf[0] != "<":
        return False
    rest = buf[1:]
    if rest.startswith("/"):
        rest = rest[1:]
    rest = rest.lstrip()
    if not rest:
        return True
    # Must begin with one or more '|' or '｜' followed by 'DSML'
    pipe_stripped = rest.lstrip("|｜")
    if pipe_stripped == rest:
        return False
    if not pipe_stripped:
        return True
    target = "DSML"
    upper = pipe_stripped.upper()
    if len(upper) <= len(target):
        return target.startswith(upper)
    return upper.startswith(target)


class StreamingActionSanitizer:
    """Incremental chunk filter that strips [动作:...] and DSML markup before SSE emission."""

    def __init__(self) -> None:
        self._buf: str = ""
        self._dsml_mode: bool = False
        self._emitted_chunks: list[str] = []
        self._leading_trimmed: bool = False
        self._action: Optional[ActionEnum] = None
        self._action_emitted: bool = False

    def feed(self, chunk: str) -> tuple[Optional[ActionEnum], str]:
        """Process one streamed text delta, returning (newly_detected_action, safe_text_delta)."""
        if not chunk:
            return None, ""

        self._buf += chunk
        out_parts: list[str] = []

        while self._buf:
            if self._dsml_mode:
                # Accumulate until DSML markup stops or closing calls/invoke completes.
                # Because DSML blocks can span parameters, hold until we can strip or finalize.
                if contains_dsml(self._buf):
                    stripped = strip_dsml_markup(self._buf)
                    # Check if a complete DSML block closed and trailing plain text follows.
                    if "</" in self._buf and ">" in self._buf.rsplit("</", 1)[-1]:
                        tail_after = self._buf.rsplit(">", 1)[-1]
                        if tail_after and not tail_after.lstrip().startswith("<"):
                            self._dsml_mode = False
                            self._buf = tail_after
                            if stripped and not stripped.endswith(tail_after):
                                out_parts.append(stripped)
                            continue
                break

            if not self._leading_trimmed:
                stripped_ws = self._buf.lstrip()
                if not stripped_ws:
                    # Wait on leading whitespace until we know whether '[' starts the reply.
                    break
                self._buf = stripped_ws

            # Scan up to next potential tag opener '[' '【' '<'
            next_idx = -1
            for ch in ("[", "【", "<"):
                idx = self._buf.find(ch)
                if idx != -1 and (next_idx == -1 or idx < next_idx):
                    next_idx = idx

            if next_idx == -1:
                out_parts.append(self._buf)
                self._leading_trimmed = True
                self._buf = ""
                break

            if next_idx > 0:
                out_parts.append(self._buf[:next_idx])
                self._leading_trimmed = True
                self._buf = self._buf[next_idx:]

            opener = self._buf[0]
            if opener in "[【":
                closer = "]" if opener == "[" else "】"
                alt_closer = "】" if opener == "[" else "]"
                end_idx = -1
                for candidate in (self._buf.find(closer), self._buf.find(alt_closer)):
                    if candidate != -1 and (end_idx == -1 or candidate < end_idx):
                        end_idx = candidate

                if end_idx != -1:
                    candidate_tag = self._buf[: end_idx + 1]
                    m = _ACTION_TAG_RE.fullmatch(candidate_tag)
                    if m:
                        val = m[1] if m[1] is not None else m[2]
                        parsed = normalize_action_alias(val)
                        if self._action is None and parsed is not None:
                            self._action = parsed
                        self._buf = self._buf[end_idx + 1 :]
                        if not self._leading_trimmed:
                            self._buf = self._buf.lstrip()
                        continue
                    # Not an action tag (e.g. [1] or [注]) — emit literally
                    out_parts.append(candidate_tag)
                    self._leading_trimmed = True
                    self._buf = self._buf[end_idx + 1 :]
                    continue

                if _could_be_action_tag_prefix(self._buf):
                    # Need more chunks to complete [动作:...]
                    break

                # Definitely not an action tag; emit '[' and continue scanning
                out_parts.append(self._buf[0])
                self._leading_trimmed = True
                self._buf = self._buf[1:]
                continue

            # opener == '<'
            if _could_be_dsml_prefix(self._buf):
                self._dsml_mode = True
                break
            out_parts.append(self._buf[0])
            self._leading_trimmed = True
            self._buf = self._buf[1:]

        delta = "".join(out_parts)
        if delta:
            self._emitted_chunks.append(delta)

        new_action: Optional[ActionEnum] = None
        if self._action is not None and not self._action_emitted:
            new_action = self._action
            self._action_emitted = True
        return new_action, delta

    def finalize(self, *, fallback_emotion_label: str = "") -> tuple[str, ActionEnum]:
        """Flush buffered tail safely and return (full_clean_reply, final_action)."""
        tail = self._buf
        self._buf = ""
        self._dsml_mode = False
        if tail:
            clean_tail = strip_dsml_markup(tail) if contains_dsml(tail) else tail
            clean_tail, tail_action = extract_action_tag(clean_tail)
            if self._action is None and tail_action is not None:
                self._action = tail_action
            if clean_tail:
                self._emitted_chunks.append(clean_tail)

        combined = "".join(self._emitted_chunks)
        clean_reply, final_action = parse_structured_output(
            combined, fallback_emotion_label=fallback_emotion_label
        )
        resolved_action = self._action or final_action
        return clean_reply, resolved_action
