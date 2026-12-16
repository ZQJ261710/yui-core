"""Async OpenAI-compatible LLM client with model fallback, SSE streaming, DSML recovery, and usage tracking."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from threading import RLock
from types import SimpleNamespace
from typing import Any, Optional

import httpx
from openai import AsyncOpenAI

from kernel import time_utils
from kernel.config import KernelConfig
from kernel.llm.dsml import contains_dsml, parse_dsml_tool_calls, strip_dsml_markup
from kernel.llm.output_parser import StreamingActionSanitizer, parse_structured_output
from kernel.storage.repositories import KernelRepository

_LOGGER = logging.getLogger(__name__)

DEFAULT_GEMINI_FALLBACK_LADDER = (
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-argon",
    "gemini-3.1-pro-preview",
    "gemini-3-pro-preview",
    "gemini-pro-latest",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
)

_GEMINI_STABLE_FALLBACKS = (
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
)

_VISION_ERROR_MARKERS = (
    "image",
    "vision",
    "multimodal",
    "text-only",
    "text only",
    "image_url",
    "content must be a string",
    "invalid type",
)


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _count(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def extract_usage_counts(resp_or_usage: Any) -> dict[str, int]:
    """Extract token counts from an OpenAI/DeepSeek response or usage object."""
    usage = _field(resp_or_usage, "usage")
    if usage is None:
        usage = resp_or_usage
    prompt = _count(_field(usage, "prompt_tokens"))
    completion = _count(_field(usage, "completion_tokens"))
    cached = _field(_field(usage, "prompt_tokens_details"), "cached_tokens")
    if cached is None:
        cached = _field(usage, "prompt_cache_hit_tokens")
    total = _field(usage, "total_tokens")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": _count(cached),
        "total_tokens": prompt + completion if total is None else _count(total),
    }


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from model output (tolerating code fences and trailing commas)."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Model returned empty text (expected JSON)")

    if "```" in cleaned:
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        else:
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    decoder = json.JSONDecoder()
    candidates = [cleaned, re.sub(r",\s*([}\]])", r"\1", cleaned)]

    last_err: Optional[Exception] = None
    for cand in candidates:
        pos = 0
        while True:
            idx = cand.find("{", pos)
            if idx == -1:
                break
            try:
                obj, _ = decoder.raw_decode(cand, idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError as exc:
                last_err = exc
            pos = idx + 1

    if last_err is not None:
        raise ValueError(f"JSON decode failed: {last_err}")
    raise ValueError("No valid JSON object found in model output")


def _dump_message_model(value: Any) -> dict[str, Any]:
    dump = getattr(value, "model_dump", None)
    return dump(exclude_none=True) if callable(dump) else {}


def _get_provider_field(value: Any, dumped: dict[str, Any], name: str) -> Any:
    field = getattr(value, name, None)
    if field is not None:
        return field
    extra = getattr(value, "model_extra", None) or {}
    return extra.get(name, dumped.get(name))


def _serialize_assistant_tool_call(tc: Any) -> dict[str, Any]:
    dumped = _dump_message_model(tc)
    function: dict[str, Any] = {
        "name": tc.function.name,
        "arguments": tc.function.arguments or "{}",
    }
    serialized: dict[str, Any] = {"id": tc.id, "type": "function", "function": function}
    for name in ("extra_content", "thought_signature"):
        field = _get_provider_field(tc, dumped, name)
        if field is not None:
            serialized[name] = field

    function_dump = dumped.get("function") or _dump_message_model(tc.function)
    signature = _get_provider_field(tc.function, function_dump, "thought_signature")
    if signature is not None:
        function["thought_signature"] = signature
    return serialized


def _is_fallback_trigger_error(exc: Exception) -> tuple[bool, bool, str, int]:
    """Return (should_fallback, should_cooldown, reason, min_cooldown_sec)."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None and getattr(exc, "response", None) is not None:
        status_code = getattr(exc.response, "status_code", None)
    msg = str(exc).lower()

    if status_code in (401, 403):
        return False, False, f"auth_{status_code}", 0
    if status_code == 400 and "quota" not in msg and "rate limit" not in msg:
        return False, False, "bad_request_400", 0

    is_quota = (
        status_code == 429
        or "error code: 429" in msg
        or "resource_exhausted" in msg
        or "quota" in msg
        or "rate limit" in msg
        or "too many requests" in msg
        or "ratelimit" in type(exc).__name__.lower()
    )
    if is_quota:
        min_cd = 900 if ("daily" in msg or "per_day" in msg or "day" in msg) else 0
        return True, True, "quota_429", min_cd

    if (
        status_code in (503, 529)
        or "error code: 503" in msg
        or "error code: 529" in msg
        or "overloaded" in msg
        or "service unavailable" in msg
    ):
        return True, True, f"overloaded_{status_code or 503}", 0

    if status_code == 404 or "not found" in msg or "does not exist" in msg:
        return True, True, "not_found_404", 0

    if (
        isinstance(exc, (TimeoutError, httpx.TimeoutException))
        or "timed out" in msg
        or "timeout" in type(exc).__name__.lower()
    ):
        return True, True, "timeout", 0

    return False, False, type(exc).__name__, 0


def _is_vision_rejection(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    detail = str(exc).casefold()
    if status in (400, 413, 415, 422) and any(m in detail for m in _VISION_ERROR_MARKERS):
        return True
    return status is None and any(m in detail for m in _VISION_ERROR_MARKERS)


class LLMClient:
    """Async LLM client supporting tool calling, DeepSeek DSML recovery, and SSE streaming."""

    def __init__(
        self,
        config: KernelConfig,
        *,
        repo: Optional[KernelRepository] = None,
        primary_client: Any = None,
        aux_client: Any = None,
    ) -> None:
        self._config = config
        self._repo = repo
        self._injected_primary = primary_client
        self._injected_aux = aux_client
        self._primary_client: Optional[AsyncOpenAI] = None
        self._aux_client: Optional[AsyncOpenAI] = None
        self._lock = RLock()
        self._in_flight: dict[str, tuple[str, float]] = {}
        self._cooldown_until: dict[str, float] = {}
        self._last_active_model: str = ""

    def has_api_key(self) -> bool:
        return bool(self._config.llm_api_key) or self._injected_primary is not None

    def clear_cooldowns(self) -> None:
        with self._lock:
            self._cooldown_until.clear()
            self._last_active_model = ""

    async def aclose(self) -> None:
        """Close owned AsyncOpenAI HTTP clients cleanly on app shutdown."""
        with self._lock:
            clients = [c for c in (self._primary_client, self._aux_client) if c is not None]
            self._primary_client = None
            self._aux_client = None
        for client in clients:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res

    def get_runtime_health(self) -> dict[str, Any]:
        now = time.monotonic()
        watchdog_sec = max(60.0, self._config.llm_timeout_sec + 15.0)
        with self._lock:
            expired = [m for m, until in self._cooldown_until.items() if until <= now]
            for m in expired:
                self._cooldown_until.pop(m, None)
            calls = [
                {"id": cid, "source": src, "elapsed_sec": max(0.0, now - started)}
                for cid, (src, started) in self._in_flight.items()
            ]
            cooled_down = [
                {"model": m, "remaining_sec": max(1, int(round(until - now)))}
                for m, until in sorted(self._cooldown_until.items(), key=lambda item: item[1])
            ]
            active_model = self._last_active_model or self._config.llm_model
        stalled = sum(c["elapsed_sec"] > watchdog_sec for c in calls)
        return {
            "healthy": stalled == 0,
            "in_flight": len(calls),
            "stalled": stalled,
            "configured_model": self._config.llm_model,
            "active_model": active_model,
            "cooled_down_models": cooled_down,
        }

    def get_fallback_candidates(self, primary_model: str) -> list[str]:
        primary = (primary_model or "").strip()
        if not primary:
            return []
        if not self._config.auto_fallback:
            return [primary]

        candidates = [primary]
        bare = primary.lower().removeprefix("models/")
        seen_bare = {bare}
        if self._config.fallback_models:
            for item in self._config.fallback_models:
                item_bare = item.lower().removeprefix("models/")
                if item_bare not in seen_bare:
                    seen_bare.add(item_bare)
                    candidates.append(item)
            return candidates

        if bare.startswith("gemini-"):
            prefix = "models/" if primary.lower().startswith("models/") else ""
            if bare in DEFAULT_GEMINI_FALLBACK_LADDER:
                idx = DEFAULT_GEMINI_FALLBACK_LADDER.index(bare)
                tail: tuple[str, ...] = DEFAULT_GEMINI_FALLBACK_LADDER[idx + 1 :]
            elif "lite" in bare:
                tail = tuple(m for m in _GEMINI_STABLE_FALLBACKS if m.endswith("-lite"))
            elif "flash" in bare:
                tail = tuple(m for m in _GEMINI_STABLE_FALLBACKS if "-flash" in m)
            else:
                tail = _GEMINI_STABLE_FALLBACKS
            for item in tail:
                if item not in seen_bare:
                    seen_bare.add(item)
                    candidates.append(prefix + item)
        return candidates

    def _get_primary(self) -> tuple[Any, str]:
        if self._injected_primary is not None:
            return self._injected_primary, self._config.llm_model
        with self._lock:
            if self._primary_client is None:
                self._primary_client = AsyncOpenAI(
                    api_key=self._config.llm_api_key,
                    base_url=self._config.llm_base_url,
                    timeout=self._config.llm_timeout_sec,
                )
            return self._primary_client, self._config.llm_model

    def _get_aux(self) -> tuple[Any, str]:
        if not self._config.aux_model:
            if self._injected_aux is not None:
                return self._injected_aux, self._config.llm_model
            return self._get_primary()
        if self._injected_aux is not None:
            return self._injected_aux, self._config.aux_model
        with self._lock:
            if self._aux_client is None:
                self._aux_client = AsyncOpenAI(
                    api_key=self._config.aux_api_key or self._config.llm_api_key,
                    base_url=self._config.aux_base_url or self._config.llm_base_url,
                    timeout=self._config.llm_timeout_sec,
                )
            return self._aux_client, self._config.aux_model

    def _record_usage(
        self,
        *,
        user_id: str,
        channel: str,
        source: str,
        model: str,
        is_background: bool,
        counts: dict[str, int],
    ) -> None:
        if self._repo is None:
            return
        try:
            self._repo.record_usage(
                user_id=user_id,
                channel=channel,
                source=source,
                model=model,
                is_background=is_background,
                requests=1,
                prompt_tokens=counts.get("prompt_tokens", 0),
                completion_tokens=counts.get("completion_tokens", 0),
                cached_tokens=counts.get("cached_tokens", 0),
                total_tokens=counts.get("total_tokens", 0),
                usage_date=time_utils.local_date_str(self._config.timezone),
            )
        except Exception:
            _LOGGER.exception("Failed to record LLM token usage")

    def _ordered_candidates(self, model: str, *, allow_fallback: bool) -> list[str]:
        candidates = (
            self.get_fallback_candidates(model) or [model] if allow_fallback else [model]
        )
        now = time.monotonic()
        with self._lock:
            active = [m for m in candidates if self._cooldown_until.get(m, 0.0) <= now]
        return active if active else list(reversed(candidates))

    async def _tracked_completion(
        self,
        client: Any,
        model: str,
        *,
        user_id: str,
        channel: str,
        source: str,
        is_background: bool,
        allow_fallback: bool = True,
        **kwargs: Any,
    ) -> tuple[Any, str, dict[str, int]]:
        ordered = self._ordered_candidates(model, allow_fallback=allow_fallback)
        cooldown_base = self._config.fallback_cooldown_sec
        last_exc: Optional[Exception] = None

        for idx, candidate in enumerate(ordered):
            call_id = uuid.uuid4().hex
            with self._lock:
                self._in_flight[call_id] = (source, time.monotonic())
            try:
                resp = await client.chat.completions.create(model=candidate, **kwargs)
            except Exception as exc:
                last_exc = exc
                should_fb, should_cd, reason, min_cd = _is_fallback_trigger_error(exc)
                if not should_fb or idx >= len(ordered) - 1:
                    raise
                if should_cd:
                    with self._lock:
                        self._cooldown_until[candidate] = time.monotonic() + max(
                            cooldown_base, min_cd
                        )
                _LOGGER.warning(
                    "LLM fallback %s -> %s (%s)", candidate, ordered[idx + 1], reason
                )
                continue
            finally:
                with self._lock:
                    self._in_flight.pop(call_id, None)

            with self._lock:
                self._last_active_model = candidate
                self._cooldown_until.pop(candidate, None)
            counts = extract_usage_counts(resp)
            self._record_usage(
                user_id=user_id,
                channel=channel,
                source=source,
                model=candidate,
                is_background=is_background,
                counts=counts,
            )
            return resp, candidate, counts

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No LLM model candidates available")

    async def _create_completion_no_tools(
        self,
        client: Any,
        model: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        *,
        user_id: str,
        channel: str,
        source: str,
        is_background: bool,
        temperature: float = 0.8,
        max_tokens: int = 2048,
        allow_fallback: bool = True,
    ) -> tuple[Any, str, dict[str, int]]:
        if tools:
            try:
                return await self._tracked_completion(
                    client,
                    model,
                    user_id=user_id,
                    channel=channel,
                    source=source,
                    is_background=is_background,
                    allow_fallback=allow_fallback,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    messages=messages,
                    tools=tools,
                    tool_choice="none",
                )
            except Exception as exc:
                err_low = str(exc).lower()
                if not any(k in err_low for k in ("tool", "function", "400", "unsupported", "none")):
                    raise

        plain_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg["role"] == "tool":
                continue
            if "tool_calls" in msg:
                if msg.get("content"):
                    plain_messages.append({"role": "assistant", "content": msg["content"]})
            else:
                plain_messages.append(msg)

        return await self._tracked_completion(
            client,
            model,
            user_id=user_id,
            channel=channel,
            source=source,
            is_background=is_background,
            allow_fallback=allow_fallback,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=plain_messages,
        )

    async def _sanitize_or_recover_text(
        self,
        client: Any,
        model: str,
        messages: list[dict[str, Any]],
        raw_content: str,
        *,
        tools: Optional[list[dict[str, Any]]],
        user_id: str,
        channel: str,
        source: str,
        is_background: bool,
        temperature: float,
        max_tokens: int,
        allow_fallback: bool,
        usage_acc: dict[str, int],
    ) -> str:
        had_dsml = contains_dsml(raw_content)
        text = strip_dsml_markup(raw_content) if had_dsml else (raw_content or "").strip()
        if had_dsml and not text:
            _LOGGER.warning("Pure DSML emitted at terminal step; running plain-text recovery pass")
            messages.append(
                {
                    "role": "user",
                    "content": "不要再调用任何工具，直接用简短自然的话告诉我目前已经查到的结果就好。",
                }
            )
            resp, _, counts = await self._create_completion_no_tools(
                client,
                model,
                messages,
                tools=tools,
                user_id=user_id,
                channel=channel,
                source=source,
                is_background=is_background,
                temperature=temperature,
                max_tokens=max_tokens,
                allow_fallback=allow_fallback,
            )
            _accumulate_usage(usage_acc, counts)
            text = strip_dsml_markup(resp.choices[0].message.content or "")
        return text

    @staticmethod
    def _fallback_vision_to_text(messages: list[dict[str, Any]]) -> bool:
        """If the last user turn contains image_url parts, replace with a text-only note."""
        if not messages:
            return False
        last = messages[-1]
        content = last.get("content")
        if not isinstance(content, list):
            return False
        text_parts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        base_text = "\n".join(filter(None, text_parts)).strip()
        last["content"] = (
            f"{base_text}\n\n（注：用户刚才发来了图片，但当前模型接口不支持直接识图，"
            "请如实说明当前模型暂不支持直接看图。）"
        )
        return True

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_executor: Optional[Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]] = None,
        user_id: str = "owner",
        channel: str = "web",
        source: str = "chat",
        fallback_emotion_label: str = "",
        is_background: bool = False,
        temperature: float = 0.8,
        max_tokens: int = 2048,
        post_tool_max_tokens: Optional[int] = None,
        max_steps: int = 6,
        max_total_calls: int = 8,
        max_calls_per_step: int = 2,
        max_tool_budget_sec: float = 55.0,
    ) -> dict[str, Any]:
        """Run an async completion with optional multi-step tools and DSML recovery."""
        work_msgs = [dict(m) for m in messages]
        client, model = self._get_primary()
        use_tools = bool(tools and tool_executor)
        active_model: Optional[str] = None

        tool_trace: list[dict[str, Any]] = []
        pending_approvals: list[dict[str, Any]] = []
        attachments: list[dict[str, Any]] = []
        usage_acc = _empty_usage()

        async def _call_with_vision_guard(coro_factory: Callable[[], Awaitable[Any]]) -> Any:
            try:
                return await coro_factory()
            except Exception as exc:
                if _is_vision_rejection(exc) and self._fallback_vision_to_text(work_msgs):
                    return await coro_factory()
                raise

        turn_start: Optional[float] = None
        total_calls = 0
        seen_calls: set[tuple[str, str]] = set()
        raw_text = ""

        for _ in range(max_steps if use_tools else 1):
            step_max_tokens = (
                post_tool_max_tokens
                if (total_calls > 0 and post_tool_max_tokens is not None)
                else max_tokens
            )
            budget_ok = total_calls < max_total_calls and (
                turn_start is None or (time.monotonic() - turn_start) < max_tool_budget_sec
            )
            if use_tools and budget_ok:
                try:
                    resp, active_model, counts = await _call_with_vision_guard(
                        lambda: self._tracked_completion(
                            client,
                            active_model or model,
                            user_id=user_id,
                            channel=channel,
                            source=source,
                            is_background=is_background,
                            allow_fallback=active_model is None,
                            temperature=temperature,
                            max_tokens=step_max_tokens,
                            messages=work_msgs,
                            tools=tools,
                            tool_choice="auto",
                        )
                    )
                except Exception as exc:
                    err_low = str(exc).lower()
                    if any(k in err_low for k in ("tool", "function", "400", "unsupported")):
                        _LOGGER.warning("Model does not support Function Calling; falling back to plain text: %s", exc)
                        use_tools = False
                        resp, active_model, counts = await _call_with_vision_guard(
                            lambda: self._create_completion_no_tools(
                                client,
                                active_model or model,
                                work_msgs,
                                tools=None,
                                user_id=user_id,
                                channel=channel,
                                source=source,
                                is_background=is_background,
                                temperature=temperature,
                                max_tokens=step_max_tokens,
                                allow_fallback=active_model is None,
                            )
                        )
                    else:
                        raise
            else:
                resp, active_model, counts = await _call_with_vision_guard(
                    lambda: self._create_completion_no_tools(
                        client,
                        active_model or model,
                        work_msgs,
                        tools=tools if use_tools else None,
                        user_id=user_id,
                        channel=channel,
                        source=source,
                        is_background=is_background,
                        temperature=temperature,
                        max_tokens=step_max_tokens,
                        allow_fallback=active_model is None,
                    )
                )

            _accumulate_usage(usage_acc, counts)
            if turn_start is None:
                turn_start = time.monotonic()

            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []
            assistant_content = msg.content or ""

            if use_tools and budget_ok and not tool_calls and contains_dsml(assistant_content):
                cleaned_content, dsml_calls = parse_dsml_tool_calls(assistant_content)
                if dsml_calls:
                    tool_calls = dsml_calls
                    assistant_content = cleaned_content
                    _LOGGER.warning("Recovered %d DSML tool call(s) from assistant text", len(dsml_calls))

            if use_tools and budget_ok and tool_calls and tool_executor is not None:
                assistant_turn: dict[str, Any] = {
                    "role": "assistant",
                    "content": (
                        strip_dsml_markup(assistant_content)
                        if contains_dsml(assistant_content)
                        else assistant_content
                    ),
                    "tool_calls": [_serialize_assistant_tool_call(tc) for tc in tool_calls],
                }
                extra_content = _get_provider_field(msg, _dump_message_model(msg), "extra_content")
                if extra_content is not None:
                    assistant_turn["extra_content"] = extra_content
                work_msgs.append(assistant_turn)

                total_calls += await _execute_tool_batch(
                    tool_calls=tool_calls,
                    tool_executor=tool_executor,
                    work_msgs=work_msgs,
                    seen_calls=seen_calls,
                    total_calls=total_calls,
                    max_calls_per_step=max_calls_per_step,
                    max_total_calls=max_total_calls,
                    turn_start=turn_start,
                    max_tool_budget_sec=max_tool_budget_sec,
                    tool_trace=tool_trace,
                    pending_approvals=pending_approvals,
                    attachments=attachments,
                )
                continue

            raw_text = await self._sanitize_or_recover_text(
                client,
                active_model or model,
                work_msgs,
                assistant_content,
                tools=tools if use_tools else None,
                user_id=user_id,
                channel=channel,
                source=source,
                is_background=is_background,
                temperature=temperature,
                max_tokens=step_max_tokens,
                allow_fallback=active_model is None,
                usage_acc=usage_acc,
            )
            break
        else:
            step_max_tokens = (
                post_tool_max_tokens
                if (total_calls > 0 and post_tool_max_tokens is not None)
                else max_tokens
            )
            resp, active_model, counts = await _call_with_vision_guard(
                lambda: self._create_completion_no_tools(
                    client,
                    active_model or model,
                    work_msgs,
                    tools=tools if use_tools else None,
                    user_id=user_id,
                    channel=channel,
                    source=source,
                    is_background=is_background,
                    temperature=temperature,
                    max_tokens=step_max_tokens,
                    allow_fallback=active_model is None,
                )
            )
            _accumulate_usage(usage_acc, counts)
            raw_text = await self._sanitize_or_recover_text(
                client,
                active_model or model,
                work_msgs,
                resp.choices[0].message.content or "",
                tools=tools if use_tools else None,
                user_id=user_id,
                channel=channel,
                source=source,
                is_background=is_background,
                temperature=temperature,
                max_tokens=step_max_tokens,
                allow_fallback=active_model is None,
                usage_acc=usage_acc,
            )

        clean_reply, action = parse_structured_output(
            raw_text, fallback_emotion_label=fallback_emotion_label
        )
        return {
            "reply": clean_reply,
            "action": action.value,
            "tool_trace": tool_trace,
            "pending_approvals": pending_approvals,
            "attachments": attachments,
            "usage": usage_acc,
            "model": active_model or model,
        }

    async def stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_executor: Optional[Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]] = None,
        user_id: str = "owner",
        channel: str = "web",
        source: str = "chat",
        fallback_emotion_label: str = "",
        temperature: float = 0.8,
        max_tokens: int = 2048,
        post_tool_max_tokens: Optional[int] = None,
        max_steps: int = 6,
        max_total_calls: int = 8,
        max_calls_per_step: int = 2,
        max_tool_budget_sec: float = 55.0,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream SSE events: 'tool', 'action', 'delta', and final 'done' with structured reply."""
        work_msgs = [dict(m) for m in messages]
        client, model = self._get_primary()
        use_tools = bool(tools and tool_executor)
        active_model: Optional[str] = None

        tool_trace: list[dict[str, Any]] = []
        pending_approvals: list[dict[str, Any]] = []
        attachments: list[dict[str, Any]] = []
        usage_acc = _empty_usage()

        turn_start: Optional[float] = None
        total_calls = 0
        seen_calls: set[tuple[str, str]] = set()
        action_emitted = False
        final_reply = ""
        final_action = parse_structured_output("", fallback_emotion_label=fallback_emotion_label)[1]

        async def _open_stream(target_model: str, **kwargs: Any) -> tuple[Any, str]:
            ordered = self._ordered_candidates(target_model, allow_fallback=active_model is None)
            last_exc: Optional[Exception] = None
            for idx, candidate in enumerate(ordered):
                try:
                    try:
                        stream = await client.chat.completions.create(
                            model=candidate,
                            stream=True,
                            stream_options={"include_usage": True},
                            **kwargs,
                        )
                    except Exception as opt_exc:
                        if "stream_options" in str(opt_exc).lower():
                            stream = await client.chat.completions.create(
                                model=candidate, stream=True, **kwargs
                            )
                        else:
                            raise
                    return stream, candidate
                except Exception as exc:
                    last_exc = exc
                    should_fb, should_cd, _, min_cd = _is_fallback_trigger_error(exc)
                    if not should_fb or idx >= len(ordered) - 1:
                        raise
                    if should_cd:
                        with self._lock:
                            self._cooldown_until[candidate] = time.monotonic() + max(
                                self._config.fallback_cooldown_sec, min_cd
                            )
            assert last_exc is not None
            raise last_exc

        for _ in range(max_steps if use_tools else 1):
            step_max_tokens = (
                post_tool_max_tokens
                if (total_calls > 0 and post_tool_max_tokens is not None)
                else max_tokens
            )
            budget_ok = total_calls < max_total_calls and (
                turn_start is None or (time.monotonic() - turn_start) < max_tool_budget_sec
            )
            step_kwargs: dict[str, Any] = {
                "temperature": temperature,
                "max_tokens": step_max_tokens,
                "messages": work_msgs,
            }
            if use_tools and budget_ok:
                step_kwargs["tools"] = tools
                step_kwargs["tool_choice"] = "auto"

            try:
                stream, active_model = await _open_stream(active_model or model, **step_kwargs)
            except Exception as exc:
                if _is_vision_rejection(exc) and self._fallback_vision_to_text(work_msgs):
                    step_kwargs["messages"] = work_msgs
                    stream, active_model = await _open_stream(active_model or model, **step_kwargs)
                elif use_tools and any(k in str(exc).lower() for k in ("tool", "function", "400", "unsupported")):
                    use_tools = False
                    step_kwargs.pop("tools", None)
                    step_kwargs.pop("tool_choice", None)
                    stream, active_model = await _open_stream(active_model or model, **step_kwargs)
                else:
                    raise

            if turn_start is None:
                turn_start = time.monotonic()

            sanitizer = StreamingActionSanitizer()
            raw_content_parts: list[str] = []
            tool_call_acc: dict[int, dict[str, str]] = {}
            step_usage: Optional[dict[str, int]] = None

            async for chunk in stream:
                chunk_usage = _field(chunk, "usage")
                if chunk_usage is not None:
                    step_usage = extract_usage_counts(chunk_usage)
                choices = _field(chunk, "choices") or []
                if not choices:
                    continue
                delta = _field(choices[0], "delta")
                if delta is None:
                    continue

                delta_tcs = _field(delta, "tool_calls") or []
                for tc_delta in delta_tcs:
                    idx = int(_field(tc_delta, "index") or 0)
                    slot = tool_call_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    tc_id = _field(tc_delta, "id")
                    if tc_id:
                        slot["id"] = str(tc_id)
                    fn = _field(tc_delta, "function")
                    if fn is not None:
                        fn_name = _field(fn, "name")
                        fn_args = _field(fn, "arguments")
                        if fn_name:
                            slot["name"] += str(fn_name)
                        if fn_args:
                            slot["arguments"] += str(fn_args)

                piece = _field(delta, "content")
                if isinstance(piece, str) and piece:
                    raw_content_parts.append(piece)
                    if not tool_call_acc:
                        detected_action, safe_delta = sanitizer.feed(piece)
                        if detected_action is not None and not action_emitted:
                            action_emitted = True
                            yield {"event": "action", "data": {"action": detected_action.value}}
                        if safe_delta:
                            yield {"event": "delta", "data": {"text": safe_delta}}

            if step_usage is not None:
                _accumulate_usage(usage_acc, step_usage)
                self._record_usage(
                    user_id=user_id,
                    channel=channel,
                    source=source,
                    model=active_model or model,
                    is_background=False,
                    counts=step_usage,
                )

            raw_step_text = "".join(raw_content_parts)
            tool_calls = [
                SimpleNamespace(
                    id=slot["id"] or f"call_{idx}",
                    type="function",
                    function=SimpleNamespace(name=slot["name"], arguments=slot["arguments"] or "{}"),
                )
                for idx, slot in sorted(tool_call_acc.items())
                if slot["name"]
            ]

            if use_tools and budget_ok and not tool_calls and contains_dsml(raw_step_text):
                cleaned_dsml, dsml_calls = parse_dsml_tool_calls(raw_step_text)
                if dsml_calls:
                    tool_calls = dsml_calls
                    raw_step_text = cleaned_dsml

            if use_tools and budget_ok and tool_calls and tool_executor is not None:
                work_msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            strip_dsml_markup(raw_step_text)
                            if contains_dsml(raw_step_text)
                            else raw_step_text
                        ),
                        "tool_calls": [_serialize_assistant_tool_call(tc) for tc in tool_calls],
                    }
                )
                before_len = len(tool_trace)
                total_calls += await _execute_tool_batch(
                    tool_calls=tool_calls,
                    tool_executor=tool_executor,
                    work_msgs=work_msgs,
                    seen_calls=seen_calls,
                    total_calls=total_calls,
                    max_calls_per_step=max_calls_per_step,
                    max_total_calls=max_total_calls,
                    turn_start=turn_start,
                    max_tool_budget_sec=max_tool_budget_sec,
                    tool_trace=tool_trace,
                    pending_approvals=pending_approvals,
                    attachments=attachments,
                )
                for item in tool_trace[before_len:]:
                    yield {"event": "tool", "data": item}
                continue

            if contains_dsml(raw_step_text) and not strip_dsml_markup(raw_step_text):
                recovered = await self._sanitize_or_recover_text(
                    client,
                    active_model or model,
                    work_msgs,
                    raw_step_text,
                    tools=tools if use_tools else None,
                    user_id=user_id,
                    channel=channel,
                    source=source,
                    is_background=False,
                    temperature=temperature,
                    max_tokens=step_max_tokens,
                    allow_fallback=active_model is None,
                    usage_acc=usage_acc,
                )
                final_reply, final_action = parse_structured_output(
                    recovered, fallback_emotion_label=fallback_emotion_label
                )
                if not action_emitted:
                    action_emitted = True
                    yield {"event": "action", "data": {"action": final_action.value}}
                if final_reply:
                    yield {"event": "delta", "data": {"text": final_reply}}
                break

            final_reply, final_action = sanitizer.finalize(
                fallback_emotion_label=fallback_emotion_label
            )
            if not action_emitted:
                action_emitted = True
                yield {"event": "action", "data": {"action": final_action.value}}
            break
        else:
            step_max_tokens = (
                post_tool_max_tokens
                if (total_calls > 0 and post_tool_max_tokens is not None)
                else max_tokens
            )
            # Step budget reached after tool calls -> final plain completion
            resp, active_model, counts = await self._create_completion_no_tools(
                client,
                active_model or model,
                work_msgs,
                tools=tools if use_tools else None,
                user_id=user_id,
                channel=channel,
                source=source,
                is_background=False,
                temperature=temperature,
                max_tokens=step_max_tokens,
                allow_fallback=active_model is None,
            )
            _accumulate_usage(usage_acc, counts)
            recovered = await self._sanitize_or_recover_text(
                client,
                active_model or model,
                work_msgs,
                resp.choices[0].message.content or "",
                tools=tools if use_tools else None,
                user_id=user_id,
                channel=channel,
                source=source,
                is_background=False,
                temperature=temperature,
                max_tokens=step_max_tokens,
                allow_fallback=active_model is None,
                usage_acc=usage_acc,
            )
            final_reply, final_action = parse_structured_output(
                recovered, fallback_emotion_label=fallback_emotion_label
            )
            if not action_emitted:
                yield {"event": "action", "data": {"action": final_action.value}}
            if final_reply:
                yield {"event": "delta", "data": {"text": final_reply}}

        yield {
            "event": "done",
            "data": {
                "reply": final_reply,
                "action": final_action.value,
                "tool_trace": tool_trace,
                "pending_approvals": pending_approvals,
                "attachments": attachments,
                "usage": usage_acc,
                "model": active_model or model,
            },
        }

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        user_id: str = "owner",
        channel: str = "system",
        source: str = "json_completion",
        is_background: bool = True,
        temperature: float = 0.5,
        max_tokens: int = 2048,
        use_aux: bool = True,
    ) -> dict[str, Any]:
        """Request a structured JSON object using aux (or primary) model with fallback."""
        client, model = self._get_aux() if use_aux else self._get_primary()
        try:
            resp, _, _ = await self._tracked_completion(
                client,
                model,
                user_id=user_id,
                channel=channel,
                source=source,
                is_background=is_background,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=messages,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            err_low = str(exc).lower()
            if any(k in err_low for k in ("response_format", "json_object", "400", "unsupported")):
                resp, _, _ = await self._tracked_completion(
                    client,
                    model,
                    user_id=user_id,
                    channel=channel,
                    source=source,
                    is_background=is_background,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    messages=messages,
                )
            else:
                raise

        msg = resp.choices[0].message
        raw = (getattr(msg, "content", None) or "").strip()
        if raw:
            return extract_json_object(raw)

        reasoning = (getattr(msg, "reasoning_content", None) or "").strip()
        if reasoning:
            return extract_json_object(reasoning)

        raise ValueError("Model returned empty JSON output")


def _empty_usage() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "total_tokens": 0,
    }


def _accumulate_usage(target: dict[str, int], counts: dict[str, int]) -> None:
    for key in target:
        target[key] += int(counts.get(key, 0))


async def _execute_tool_batch(
    *,
    tool_calls: list[Any],
    tool_executor: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]],
    work_msgs: list[dict[str, Any]],
    seen_calls: set[tuple[str, str]],
    total_calls: int,
    max_calls_per_step: int,
    max_total_calls: int,
    turn_start: float,
    max_tool_budget_sec: float,
    tool_trace: list[dict[str, Any]],
    pending_approvals: list[dict[str, Any]],
    attachments: list[dict[str, Any]],
) -> int:
    parsed_items: list[tuple[Any, str, dict[str, Any], str]] = []
    for tc in tool_calls:
        fn_name = tc.function.name
        raw_args = tc.function.arguments or "{}"
        try:
            parsed_args = json.loads(raw_args)
            if not isinstance(parsed_args, dict):
                parsed_args = {}
        except Exception:
            parsed_args = {}
        canon = json.dumps(parsed_args, sort_keys=True, ensure_ascii=False)
        parsed_items.append((tc, fn_name, parsed_args, canon))

    runnable_indices: list[int] = []
    slot_results: dict[int, dict[str, Any]] = {}
    round_ran = 0
    for idx, (tc, fn_name, parsed_args, canon) in enumerate(parsed_items):
        call_key = (fn_name, canon)
        if call_key in seen_calls:
            slot_results[idx] = {
                "ok": True,
                "status": "duplicate",
                "summary": fn_name,
                "message": "刚才已经查过相同内容，直接参考前面的结果即可，不用重复查。",
            }
            continue
        if (
            round_ran >= max_calls_per_step
            or (total_calls + round_ran) >= max_total_calls
            or (time.monotonic() - turn_start) >= max_tool_budget_sec
        ):
            slot_results[idx] = {
                "ok": False,
                "status": "budget_limit",
                "summary": fn_name,
                "message": "本轮工具调用次数已够多了，请直接根据已有结果回答用户。",
            }
            continue
        seen_calls.add(call_key)
        runnable_indices.append(idx)
        round_ran += 1

    if len(runnable_indices) > 1:
        results = await asyncio.gather(
            *(tool_executor(parsed_items[idx][1], parsed_items[idx][2]) for idx in runnable_indices),
            return_exceptions=True,
        )
        for idx, res in zip(runnable_indices, results):
            if isinstance(res, Exception):
                slot_results[idx] = {
                    "ok": False,
                    "status": "error",
                    "summary": parsed_items[idx][1],
                    "error": str(res),
                }
            else:
                slot_results[idx] = res
    elif len(runnable_indices) == 1:
        idx = runnable_indices[0]
        try:
            slot_results[idx] = await tool_executor(parsed_items[idx][1], parsed_items[idx][2])
        except Exception as exc:
            slot_results[idx] = {
                "ok": False,
                "status": "error",
                "summary": parsed_items[idx][1],
                "error": str(exc),
            }

    for idx, (tc, fn_name, _, _) in enumerate(parsed_items):
        exec_res = slot_results[idx]
        tool_trace.append(
            {
                "tool": fn_name,
                "status": exec_res.get("status", "executed"),
                "summary": exec_res.get("summary", fn_name),
            }
        )
        if exec_res.get("pending_approval"):
            pending_approvals.append(exec_res["pending_approval"])
        for att in exec_res.get("attachments") or []:
            attachments.append(att)

        tool_msg_payload = {
            k: v
            for k, v in exec_res.items()
            if k not in ("attachments", "pending_approval")
        }
        serialized = json.dumps(tool_msg_payload, ensure_ascii=False)
        if len(serialized) > 4000:
            serialized = serialized[:3960] + '..."}'
        work_msgs.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": serialized,
            }
        )

    return len(runnable_indices)
