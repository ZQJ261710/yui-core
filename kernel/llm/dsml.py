"""DeepSeek DSML leaked tool-call parsing, stripping, and normalization."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

_DSML_TAG_PREFIX = r"[|｜]+DSML[|｜]+\s*"
_DSML_PRESENT_RE = re.compile(r"</?\s*[|｜]+DSML[|｜]+", re.IGNORECASE)
_DSML_CALLS_BLOCK_RE = re.compile(
    r"<"
    + _DSML_TAG_PREFIX
    + r"(?:function_)?calls\b[^>]*>.*?</"
    + _DSML_TAG_PREFIX
    + r"(?:function_)?calls\s*>",
    re.DOTALL | re.IGNORECASE,
)
_DSML_INVOKE_BLOCK_RE = re.compile(
    r"<" + _DSML_TAG_PREFIX + r"invoke\b([^>]*)>(.*?)</" + _DSML_TAG_PREFIX + r"invoke\s*>",
    re.DOTALL | re.IGNORECASE,
)
_DSML_PARAM_BLOCK_RE = re.compile(
    r"<" + _DSML_TAG_PREFIX + r"parameter\b([^>]*)>(.*?)</" + _DSML_TAG_PREFIX + r"parameter\s*>",
    re.DOTALL | re.IGNORECASE,
)
_DSML_STRAY_CLOSING_RE = re.compile(r"</\s*" + _DSML_TAG_PREFIX + r"[^>]*>", re.IGNORECASE)
_DSML_TRUNCATED_TAIL_RE = re.compile(r"<" + _DSML_TAG_PREFIX + r".*$", re.DOTALL | re.IGNORECASE)
_DSML_ATTR_NAME_RE = re.compile(r"""\bname\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)
_DSML_ATTR_STRING_RE = re.compile(r"""\bstring\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)


def contains_dsml(raw_text: str) -> bool:
    """Return True if raw_text contains DeepSeek DSML markup."""
    return bool(raw_text and _DSML_PRESENT_RE.search(raw_text))


def strip_dsml_markup(raw_text: str) -> str:
    """Remove complete or truncated DeepSeek DSML tool-call markup from model text."""
    if not raw_text:
        return ""
    cleaned = _DSML_CALLS_BLOCK_RE.sub("", raw_text)
    cleaned = _DSML_INVOKE_BLOCK_RE.sub("", cleaned)
    cleaned = _DSML_PARAM_BLOCK_RE.sub("", cleaned)
    cleaned = _DSML_STRAY_CLOSING_RE.sub("", cleaned)
    cleaned = _DSML_TRUNCATED_TAIL_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def parse_dsml_tool_calls(raw_text: str) -> tuple[str, list[Any]]:
    """Parse leaked DeepSeek DSML invoke blocks into OpenAI-compatible tool_calls objects."""
    if not contains_dsml(raw_text):
        return (raw_text or "").strip(), []

    parsed_calls: list[Any] = []
    for idx, inv_match in enumerate(_DSML_INVOKE_BLOCK_RE.finditer(raw_text)):
        inv_attrs = inv_match.group(1) or ""
        inv_body = inv_match.group(2) or ""
        name_match = _DSML_ATTR_NAME_RE.search(inv_attrs)
        fn_name = (name_match.group(1) or name_match.group(2) or "").strip() if name_match else ""
        if not fn_name:
            continue

        args_dict: dict[str, Any] = {}
        for param_match in _DSML_PARAM_BLOCK_RE.finditer(inv_body):
            p_attrs = param_match.group(1) or ""
            p_val_raw = param_match.group(2) or ""
            p_name_match = _DSML_ATTR_NAME_RE.search(p_attrs)
            p_name = (
                (p_name_match.group(1) or p_name_match.group(2) or "").strip()
                if p_name_match
                else ""
            )
            if not p_name:
                continue

            str_match = _DSML_ATTR_STRING_RE.search(p_attrs)
            is_string = (
                (str_match.group(1) or str_match.group(2) or "true").strip().lower() != "false"
                if str_match
                else True
            )
            if is_string:
                args_dict[p_name] = p_val_raw
            else:
                val_trimmed = p_val_raw.strip()
                try:
                    args_dict[p_name] = json.loads(val_trimmed)
                except Exception:
                    args_dict[p_name] = val_trimmed

        parsed_calls.append(
            SimpleNamespace(
                id=f"dsml_call_{idx}",
                type="function",
                function=SimpleNamespace(
                    name=fn_name,
                    arguments=json.dumps(args_dict, ensure_ascii=False),
                ),
            )
        )

    return strip_dsml_markup(raw_text), parsed_calls
