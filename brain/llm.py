import os
from typing import Any, Optional

from openai import OpenAI

from brain.prompts import GREETING_SYSTEM_PROMPT, SUMMARY_SYSTEM_PROMPT

_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        )
    return _client


def _get_model() -> str:
    return os.getenv("LLM_MODEL", "gpt-4o-mini")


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

    resp = _get_client().chat.completions.create(
        model=_get_model(),
        temperature=0.8,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": GREETING_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    choice = resp.choices[0]
    text = (choice.message.content or "").strip().strip("“”\"'")
    print(f"[LLM GREET] finish_reason={choice.finish_reason} | text={text!r}")
    return text