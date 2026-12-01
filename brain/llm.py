import os
from datetime import datetime
from typing import Any, Optional

from openai import OpenAI

from brain.prompts import GREETING_SYSTEM_PROMPT, SUMMARY_SYSTEM_PROMPT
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
) -> str:
    if summary:
        context_block = f"用户离座前的活动摘要：{summary}"
    elif recent_logs:
        context_block = f"用户刚刚在电脑上的活动记录（尚未生成摘要）：\n{_format_logs(recent_logs[-10:])}"
    else:
        context_block = "暂无最近一小时的电脑活动记录。"

    user_msg = f"当前场景：用户刚戴上耳机连入语音频道（{channel_name}）。\n{context_block}\n请直接输出你要在他耳边说的话："
    system_prompt = get_active_system_prompt(GREETING_SYSTEM_PROMPT)

    resp = _get_client().chat.completions.create(
        model=_get_model(),
        temperature=0.8,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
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
) -> str:
    base_prompt = get_active_system_prompt(GREETING_SYSTEM_PROMPT)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    ctx_parts = [f"当前本地时间：{now_str}", f"当前对话来源：{source}"]
    if summary:
        ctx_parts.append(f"用户近期电脑活动摘要：{summary}")
    if recent_logs:
        ctx_parts.append(f"用户刚刚在电脑上打开过的窗口：\n{_format_logs(recent_logs[-8:])}")

    full_system = (
        f"{base_prompt}\n\n"
        f"---\n"
        f"[实时环境参考（仅供背景了解；仅在话题自然相关时顺嘴提及，不要每句话都强行汇报用户正在用什么软件）]\n"
        + "\n".join(ctx_parts)
        + "\n请保持人设语气自然聊天，回复适合直接阅读或语音朗读，不要输出多余的动作旁白标记。"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": full_system}]
    for item in history:
        role = item.get("role")
        content = item.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_message})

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