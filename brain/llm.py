import json
import os
import re
from datetime import datetime
from typing import Any, Optional

from openai import OpenAI

from brain import time_utils
from brain.prompts import (
    COMPANION_BASE_RULES,
    GREETING_SYSTEM_PROMPT,
    LIFE_UPDATE_SYSTEM_PROMPT,
    SUMMARY_SYSTEM_PROMPT,
)
from brain.webui_store import get_active_system_prompt, load_config

_client: Optional[OpenAI] = None
_client_sig: Optional[tuple[str, str]] = None


def _get_llm_settings() -> tuple[str, str, str]:
    cfg = load_config().get("llm", {})
    api_key = (cfg.get("api_key") or os.getenv("LLM_API_KEY") or "").strip()
    base_url = (
        cfg.get("base_url")
        or os.getenv("LLM_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip()
    model = (
        cfg.get("model")
        or os.getenv("LLM_MODEL")
        or "gpt-4o-mini"
    ).strip()
    return api_key, base_url, model


def has_api_key() -> bool:
    api_key, _, _ = _get_llm_settings()
    return bool(api_key)


def _get_client() -> OpenAI:
    global _client, _client_sig
    api_key, base_url, _ = _get_llm_settings()
    sig = (api_key, base_url)
    if _client is None or _client_sig != sig:
        _client = OpenAI(api_key=api_key, base_url=base_url)
        _client_sig = sig
    return _client


def _get_model() -> str:
    _, _, model = _get_llm_settings()
    return model


def _format_logs(logs: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- [{item['timestamp']}] {item['process_name']} | {item['window_title']}"
        for item in logs
    )


def _build_static_system_prompt() -> str:
    """Keep System Prompt 100% static per persona so prefix caching hits across turns."""
    base_prompt = get_active_system_prompt(GREETING_SYSTEM_PROMPT)
    return f"{base_prompt}\n\n---\n{COMPANION_BASE_RULES}"


def _build_history_messages(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build deterministic immutable chat history with timestamps and time-gap tags."""
    raw_msgs: list[dict[str, str]] = []
    prev_dt: Optional[datetime] = None

    for item in history:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue

        source = item.get("source") or "webui"
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        cur_dt = time_utils.parse_local_str(item.get("created_at"))

        gap_tag = ""
        if prev_dt is not None and cur_dt is not None:
            gap_sec = (cur_dt - prev_dt).total_seconds()
            if gap_sec >= 1800:
                gap_tag = f" | 距上条已过 {time_utils.format_duration_zh(gap_sec)}"

        ts_label = time_utils.format_short_timestamp(cur_dt) if cur_dt else ""

        if role == "assistant" and source == "voice_greet":
            channel_name = meta.get("channel_name") or "语音频道"
            prefix = f"[{ts_label}{gap_tag} · 语音连线] " if ts_label else "[语音连线] "
            raw_msgs.append(
                {"role": "user", "content": f"{prefix}用户进入了语音频道（{channel_name}）。"}
            )
            raw_msgs.append({"role": "assistant", "content": content})
        elif role == "user":
            src_label = {"discord": "Discord", "webui": "WebUI"}.get(source, source or "对话")
            if ts_label:
                raw_msgs.append(
                    {"role": "user", "content": f"[{ts_label}{gap_tag} · {src_label}]\n{content}"}
                )
            else:
                raw_msgs.append({"role": "user", "content": content})
        else:
            raw_msgs.append({"role": "assistant", "content": content})

        if cur_dt is not None:
            prev_dt = cur_dt

    # Ensure list does not begin with assistant and merge consecutive identical roles
    normalized: list[dict[str, str]] = []
    for msg in raw_msgs:
        if not normalized and msg["role"] == "assistant":
            continue
        if normalized and normalized[-1]["role"] == msg["role"]:
            normalized[-1]["content"] = f"{normalized[-1]['content']}\n\n{msg['content']}"
        else:
            normalized.append(msg)
    return normalized


def summarize_activities(logs: list[dict[str, Any]]) -> str:
    if not logs:
        return ""
    resp = _get_client().chat.completions.create(
        model=_get_model(),
        temperature=0.3,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": f"近期电脑活动记录：\n{_format_logs(logs)}"},
        ],
    )
    choice = resp.choices[0]
    text = (choice.message.content or "").strip()
    print(f"[LLM SUMMARY] finish_reason={choice.finish_reason} | text={text!r}")
    return text


def generate_greeting(
    summary: Optional[str],
    recent_logs: list[dict[str, Any]],
    channel_name: str,
    history: Optional[list[dict[str, Any]]] = None,
    time_context: str = "",
    life_context: str = "",
) -> str:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _build_static_system_prompt()}
    ]
    messages.extend(_build_history_messages(history or []))

    sections: list[str] = []
    if time_context:
        sections.append(f"[实时时间与状态]\n{time_context}")
    elif summary:
        sections.append(f"[近期电脑活动摘要]\n{summary}")

    if life_context:
        sections.append(life_context)

    if not summary and recent_logs:
        sections.append(f"[刚刚在电脑上打开过的窗口]\n{_format_logs(recent_logs[-10:])}")

    sections.append(
        f"[语音连线事件]\n"
        f"用户刚刚戴上耳机连入语音频道（{channel_name}）。"
        f"请结合你们最近的聊天记忆、时间流逝、你此刻正在做的事，以及他刚才在电脑前的状态，"
        f"自然地主动开口搭一句话（1~2 句口语，不超过 45 字，不要括号或星号动作描写）："
    )

    messages.append({"role": "user", "content": "\n\n".join(sections)})

    resp = _get_client().chat.completions.create(
        model=_get_model(),
        temperature=0.8,
        max_tokens=1024,
        messages=messages,
    )
    choice = resp.choices[0]
    text = (choice.message.content or "").strip().strip("“”\"'")
    print(f"[LLM GREET] finish_reason={choice.finish_reason} | text={text!r}")
    return text


def generate_chat_reply(
    user_message: str,
    history: list[dict[str, Any]],
    summary: Optional[str],
    recent_logs: list[dict[str, Any]],
    source: str = "webui",
    time_context: str = "",
    life_context: str = "",
) -> str:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _build_static_system_prompt()}
    ]
    messages.extend(_build_history_messages(history))

    sections: list[str] = []
    if time_context:
        sections.append(f"[实时时间与状态]\n{time_context}")
    else:
        now_loc = time_utils.now_local()
        fallback_lines = [
            f"当前本地时间：{time_utils.format_local_datetime(now_loc)}"
            f"（{time_utils.get_weekday_zh(now_loc)} · {time_utils.get_day_period_zh(now_loc)}）"
        ]
        if summary:
            fallback_lines.append(f"近期电脑活动摘要：{summary}")
        sections.append("[实时时间与状态]\n" + "\n".join(fallback_lines))

    if life_context:
        sections.append(life_context)

    if recent_logs:
        sections.append(f"[刚刚打开过的窗口]\n{_format_logs(recent_logs[-8:])}")

    sections.append(f"[用户消息（来源：{source}）]\n{user_message}")
    messages.append({"role": "user", "content": "\n\n".join(sections)})

    resp = _get_client().chat.completions.create(
        model=_get_model(),
        temperature=0.8,
        max_tokens=1024,
        messages=messages,
    )
    choice = resp.choices[0]
    text = (choice.message.content or "").strip()
    print(f"[LLM CHAT] source={source} | finish_reason={choice.finish_reason} | text={text!r}")
    return text


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Life update output is not a JSON object")
    return data


def generate_life_update(
    persona: dict[str, Any],
    now: datetime,
    prev_state: Optional[dict[str, Any]],
    recent_events: list[dict[str, Any]],
    recent_chat: list[dict[str, Any]],
    user_state: dict[str, Any],
) -> dict[str, str]:
    weekday = time_utils.get_weekday_zh(now)
    day_period = time_utils.get_day_period_zh(now)
    now_str = time_utils.format_local_datetime(now)

    parts = [
        f"角色名称：{persona.get('name', 'Yui')}",
        f"角色人设：\n{persona.get('system_prompt', '').strip()}",
    ]
    life_profile = (persona.get("life_profile") or "").strip()
    if life_profile:
        parts.append(f"日常作息与生活习惯：\n{life_profile}")

    parts.append(f"当前真实时间：{now_str}（{weekday} · {day_period}）")

    if prev_state:
        prev_dt = time_utils.parse_local_str(prev_state.get("updated_at"))
        elapsed_str = ""
        if prev_dt is not None:
            elapsed_str = f"（距今已过去 {time_utils.format_duration_zh((now - prev_dt).total_seconds())}）"
        parts.append(
            f"上一刻的状态{elapsed_str}：{prev_state.get('activity', '')}｜心情：{prev_state.get('mood', '')}"
        )
    else:
        parts.append("上一刻的状态：暂无（请根据当前时段与人设开启今天此刻的状态）")

    if recent_events:
        ev_lines = []
        for ev in recent_events[-5:]:
            ev_dt = time_utils.parse_local_str(ev.get("created_at"))
            hhmm = ev_dt.strftime("%H:%M") if ev_dt else ""
            ev_lines.append(f"- [{hhmm} {ev.get('day_period', '')}] {ev.get('diary_note', '')}")
        parts.append("最近 24 小时的生活轨迹：\n" + "\n".join(ev_lines))

    if recent_chat:
        chat_lines = []
        for m in recent_chat[-4:]:
            who = "用户" if m.get("role") == "user" else "你"
            snippet = (m.get("content") or "").replace("\n", " ")[:60]
            if snippet:
                chat_lines.append(f"- {who}: {snippet}")
        if chat_lines:
            parts.append("最近互动零星印象（仅供参考，不必强行围绕用户转）：\n" + "\n".join(chat_lines))

    pc_status = user_state.get("status")
    if pc_status == "AT_PC":
        parts.append("补充感知：对方此刻大概率在电脑前。")
    elif pc_status == "AWAY":
        parts.append("补充感知：对方此刻离开了电脑。")

    parts.append("请输出此刻新的 JSON 生活状态：")

    resp = _get_client().chat.completions.create(
        model=_get_model(),
        temperature=0.85,
        max_tokens=512,
        messages=[
            {"role": "system", "content": LIFE_UPDATE_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)},
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()
    parsed = _extract_json_object(raw)

    activity = str(parsed.get("activity") or "").strip() or "安静待在屋里发了会儿呆"
    mood = str(parsed.get("mood") or "").strip() or "平静"
    thought = str(parsed.get("thought") or "").strip()
    diary_note = str(parsed.get("diary_note") or "").strip() or activity
    return {
        "activity": activity,
        "mood": mood,
        "thought": thought,
        "diary_note": diary_note,
    }
