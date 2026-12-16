"""Prompt Cache-friendly message builder (static prefix + bucketed history + transient tail)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from kernel import time_utils
from kernel.llm.prompts import (
    COMPANION_BASE_RULES,
    DIGITAL_AI_SELF_AWARENESS_RULES,
)

_CHANNEL_LABELS = {
    "discord": "Discord",
    "web": "Web",
    "webui": "WebUI",
    "lingyuan_study": "学习空间",
    "live2d": "Live2D",
    "desktop": "桌面端",
    "esp32": "硬件终端",
}


def build_static_system_prompt(persona: Mapping[str, Any]) -> str:
    """Build 100% static byte-identical System Prompt per persona for prefix caching."""
    base_prompt = str(persona.get("system_prompt") or "").strip()
    if not base_prompt:
        base_prompt = "你是 Yui，温柔、敏锐的数字陪伴伙伴。"
    mode = str(persona.get("existence_mode") or "digital_ai").strip()
    if mode == "digital_ai":
        return f"{base_prompt}\n\n---\n{DIGITAL_AI_SELF_AWARENESS_RULES}\n\n{COMPANION_BASE_RULES}"
    return f"{base_prompt}\n\n---\n{COMPANION_BASE_RULES}"


def compute_bucketed_history_limit(
    total_messages: int,
    *,
    window_target: int = 20,
    bucket_size: int = 8,
) -> int:
    """Compute history slice size in step-buckets so prefix cache holds across turns."""
    total = max(0, int(total_messages))
    target = max(1, int(window_target))
    step = max(1, int(bucket_size))
    if total <= target + step - 1:
        return total
    dropped = ((total - target) // step) * step
    return max(target, total - dropped)


def slice_bucketed_history(
    messages: list[dict[str, Any]],
    *,
    total_messages: Optional[int] = None,
    window_target: int = 20,
    bucket_size: int = 8,
) -> list[dict[str, Any]]:
    """Slice messages using bucketed alignment to preserve LLM prompt cache prefixes."""
    if not messages:
        return []
    count = len(messages) if total_messages is None else int(total_messages)
    keep = compute_bucketed_history_limit(
        count, window_target=window_target, bucket_size=bucket_size
    )
    return messages[-keep:] if keep > 0 else []


def build_history_messages(
    history: list[dict[str, Any]],
    *,
    timezone: str = time_utils.DEFAULT_TIMEZONE,
) -> list[dict[str, str]]:
    """Convert persisted chat_messages rows into deterministic OpenAI chat history turns."""
    raw_msgs: list[dict[str, str]] = []
    prev_dt = None

    for item in history:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue

        channel = str(item.get("channel") or item.get("source") or "web")
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        legacy_source = str(meta.get("legacy_source") or "")
        cur_dt = time_utils.parse_timestamp(item.get("created_at"), timezone)

        gap_tag = ""
        if prev_dt is not None and cur_dt is not None:
            gap_sec = (cur_dt - prev_dt).total_seconds()
            if gap_sec >= 1800:
                gap_tag = f" | 距上条已过 {time_utils.format_duration_zh(gap_sec)}"

        ts_label = time_utils.format_short_timestamp(cur_dt) if cur_dt else ""
        event_kind = legacy_source or channel

        if role == "assistant" and event_kind == "voice_greet":
            ch_name = str(meta.get("channel_name") or "语音频道")
            prefix = f"[{ts_label}{gap_tag} · 语音连线] " if ts_label else "[语音连线] "
            raw_msgs.append({"role": "user", "content": f"{prefix}用户进入了语音频道（{ch_name}）。"})
            raw_msgs.append({"role": "assistant", "content": content})
        elif role == "assistant" and event_kind in ("proactive", "screen_watch"):
            title = str(meta.get("window_title") or "").strip()[:80]
            topic_tag = str(meta.get("topic_tag") or "").strip()
            prefix = f"[{ts_label}{gap_tag} · 主动搭话] " if ts_label or gap_tag else "[主动搭话] "
            desc = "你注意到了用户当下的状态"
            details = []
            if title:
                details.append(f"内容：「{title}」")
            if topic_tag:
                details.append(f"主题：{topic_tag}")
            if details:
                desc += f"（{'，'.join(details)}）"
            raw_msgs.append({"role": "user", "content": f"{prefix}{desc}，于是主动对用户说："})
            raw_msgs.append({"role": "assistant", "content": content})
        elif role == "assistant" and event_kind == "reminder":
            title = str(meta.get("title") or "").strip()
            prefix = f"[{ts_label}{gap_tag} · 定时提醒] " if ts_label or gap_tag else "[定时提醒] "
            rem_label = f"定时提醒「{title}」" if title else "定时提醒"
            raw_msgs.append({"role": "user", "content": f"{prefix}{rem_label}到点触发，你主动提醒用户："})
            raw_msgs.append({"role": "assistant", "content": content})
        elif role == "user":
            attachments = meta.get("attachments")
            if isinstance(attachments, list):
                img_cnt = sum(isinstance(a, dict) and a.get("type") == "image" for a in attachments)
                if img_cnt:
                    content += f"\n（附带了 {img_cnt} 张图片）"
            ch_label = _CHANNEL_LABELS.get(channel, channel or "对话")
            if ts_label:
                raw_msgs.append({"role": "user", "content": f"[{ts_label}{gap_tag} · {ch_label}]\n{content}"})
            else:
                raw_msgs.append({"role": "user", "content": content})
        else:
            raw_msgs.append({"role": "assistant", "content": content})

        if cur_dt is not None:
            prev_dt = cur_dt

    normalized: list[dict[str, str]] = []
    for msg in raw_msgs:
        if not normalized and msg["role"] == "assistant":
            continue
        if normalized and normalized[-1]["role"] == msg["role"]:
            normalized[-1]["content"] = f"{normalized[-1]['content']}\n\n{msg['content']}"
        else:
            normalized.append(msg)
    return normalized


@dataclass(slots=True)
class DynamicContext:
    """Transient per-request context appended to the tail user turn (never stored in chat history)."""

    time_context: str = ""
    time_gap_context: str = ""
    emotion_context: str = ""
    empathy_context: str = ""
    life_context: str = ""
    memory_context: str = ""
    bond_context: str = ""
    cyber_context: str = ""
    weather_context: str = ""
    desktop_context: str = ""
    online_devices_context: str = ""
    activity_context: str = ""
    client_context: dict[str, Any] = field(default_factory=dict)
    task_instruction: str = ""

    def render(self) -> str:
        header_bits = [
            bit.strip()
            for bit in (
                self.time_context,
                self.life_context,
                self.weather_context,
                self.emotion_context,
                self.activity_context,
            )
            if bit and bit.strip()
        ]
        sections: list[str] = []
        if header_bits:
            sections.append(f"（参考背景：{' | '.join(header_bits)}）")

        for block in (
            self.time_gap_context,
            self.memory_context,
            self.desktop_context,
            self.bond_context,
            self.empathy_context,
            self.cyber_context,
            self.online_devices_context,
        ):
            if block and block.strip():
                sections.append(block.strip())

        if self.client_context:
            ctx_json = json.dumps(self.client_context, ensure_ascii=False, sort_keys=True)
            sections.append(f"[当前端上下文]\n{ctx_json}")

        if self.task_instruction and self.task_instruction.strip():
            sections.append(self.task_instruction.strip())

        return "\n\n".join(sections)


def build_chat_messages(
    persona: Mapping[str, Any],
    history: list[dict[str, Any]],
    user_message: str,
    *,
    dynamic_context: Optional[DynamicContext] = None,
    user_images: Optional[list[dict[str, str]]] = None,
    timezone: str = time_utils.DEFAULT_TIMEZONE,
) -> list[dict[str, Any]]:
    """Assemble [static_system, *immutable_history, transient_dynamic_tail_user_turn]."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_static_system_prompt(persona)},
        *build_history_messages(history, timezone=timezone),
    ]

    ctx_block = dynamic_context.render() if dynamic_context is not None else ""
    user_body = (user_message or "").strip()
    parts = [p for p in (ctx_block, user_body) if p]
    text_body = "\n\n".join(parts) if parts else "（发送了消息）"

    if user_images:
        content: Any = [
            {"type": "text", "text": text_body},
            *[
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{img['mime_type']};base64,{img['data_b64']}"},
                }
                for img in user_images
            ],
        ]
    else:
        content = text_body

    messages.append({"role": "user", "content": content})
    return messages
