"""Main chat orchestration, SSE streaming, event ingestion, and non-blocking post-chat hooks."""

from __future__ import annotations

import asyncio
from datetime import timedelta
import logging
import re
from typing import Any, AsyncIterator, Optional

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.llm.client import LLMClient
from kernel.llm.prompt_builder import (
    DynamicContext,
    build_chat_messages,
    slice_bucketed_history,
)
from kernel.schemas import (
    ActionEnum,
    ChatRequest,
    ChatResponse,
    EventRequest,
    PendingApprovalItem,
    ToolTraceItem,
)
from kernel.services.activity import (
    DEFAULT_EVENT_TTL_SEC,
    DEFAULT_STM_TTL_SEC,
    build_time_awareness_block,
    classify_scene,
    filter_fresh_events,
    find_last_conversation_message,
    format_activity_digest,
    format_time_gap_block,
)
from kernel.services.bond import BondService
from kernel.services.desktop_perception import DesktopPerceptionService
from kernel.services.emotion import EmotionService
from kernel.services.habitat import HabitatService
from kernel.services.inner_mind import InnerMindService
from kernel.services.life import LifeService
from kernel.services.locks import UserLockManager
from kernel.services.memory import MemoryService
from kernel.services.mutter import MutterAndVoiceService
from kernel.services.proactive import ProactiveService
from kernel.services.tasks import BackgroundTaskManager
from kernel.storage.repositories import KernelRepository
from kernel.tools.base import ToolContext
from kernel.tools.registry import ToolRegistry, parse_confirmation_intent

_LOGGER = logging.getLogger(__name__)

_SHORT_INPUT_PUNCT_RE = re.compile(
    r"[\s\.,!?;:'\"`~～·\-_—–…，。！？；：、（）()【】\[\]{}<>《》「」『』/\\|@#$%^&*+=]+"
)
SHORT_INPUT_MAX_EFFECTIVE_CHARS = 3
SHORT_INPUT_MAX_TOKENS = 90
DEFAULT_CHAT_MAX_TOKENS = 2048


def compute_effective_input_len(text: str) -> int:
    """Compute message length after stripping whitespace and common punctuation."""
    cleaned = _SHORT_INPUT_PUNCT_RE.sub("", (text or "").strip())
    return len(cleaned)


def resolve_chat_max_tokens(
    user_text: str,
    *,
    has_images: bool = False,
    configured_max_tokens: Optional[int] = None,
    short_max_tokens: int = SHORT_INPUT_MAX_TOKENS,
) -> int:
    """Dynamically tighten max_tokens for ultra-short inputs without restricting normal turns."""
    base = (
        max(16, int(configured_max_tokens))
        if configured_max_tokens is not None and int(configured_max_tokens) > 0
        else DEFAULT_CHAT_MAX_TOKENS
    )
    if not has_images and compute_effective_input_len(user_text) <= SHORT_INPUT_MAX_EFFECTIVE_CHARS:
        return min(base, max(16, int(short_max_tokens)))
    return base


class ChatService:
    """Coordinate interactive chat, streaming, tool approvals, and background post-chat hooks."""

    def __init__(
        self,
        repo: KernelRepository,
        llm: LLMClient,
        tools: ToolRegistry,
        bus: EventBus,
        config: KernelConfig,
        tasks: BackgroundTaskManager,
        *,
        emotion: EmotionService,
        habitat: HabitatService,
        memory: MemoryService,
        life: LifeService,
        bond: BondService,
        inner_mind: InnerMindService,
        proactive: ProactiveService,
        mutter: MutterAndVoiceService,
        desktop: Optional[DesktopPerceptionService] = None,
        user_locks: Optional[UserLockManager] = None,
    ) -> None:
        self._repo = repo
        self._llm = llm
        self._tools = tools
        self._bus = bus
        self._config = config
        self._tasks = tasks
        self._emotion = emotion
        self._habitat = habitat
        self._memory = memory
        self._life = life
        self._bond = bond
        self._inner_mind = inner_mind
        self._proactive = proactive
        self._mutter = mutter
        self._desktop = desktop
        self._user_locks = user_locks if user_locks is not None else UserLockManager()

    def get_user_lock(self, user_id: str) -> asyncio.Lock:
        """Return the shared per-user asyncio.Lock so concurrent turns serialize cleanly."""
        return self._user_locks.get(user_id)

    def _prepare_turn(self, req: ChatRequest) -> dict[str, Any]:
        user_id = (req.user_id or "owner").strip() or "owner"
        profile = self._repo.get_or_create_profile(
            user_id,
            default_persona_id=self._config.default_persona_id,
            default_timezone=self._config.timezone,
        )
        persona_id = (req.persona_id or "").strip() or str(
            profile.get("active_persona_id") or self._config.default_persona_id
        )
        persona = self._repo.ensure_default_persona(persona_id)
        tz_name = str(profile.get("timezone") or self._config.timezone)
        now_utc = time_utils.now_utc()
        now_local = now_utc.astimezone(time_utils.resolve_timezone(tz_name))

        self._proactive.reset_unanswered(user_id)
        self._repo.set_active(user_id, timestamp=time_utils.to_iso_utc(now_utc))

        user_text = (req.message or "").strip()
        profile_settings = profile.get("settings") if isinstance(profile.get("settings"), dict) else {}
        cutoff_id = max(0, int(profile_settings.get("context_cutoff_id") or 0))
        history_rows = self._repo.get_recent_messages(
            user_id, limit=60, after_id=cutoff_id
        )
        total_history = self._repo.count_messages_after(user_id, cutoff_id)
        bucketed_history = slice_bucketed_history(
            history_rows, total_messages=total_history
        )
        desktop_offline_hours = (
            self._desktop.get_recent_offline_hours(user_id, now=now_utc)
            if self._desktop is not None
            else None
        )
        desktop_busy_context = (
            self._desktop.get_busy_context(user_id, now=now_utc)
            if self._desktop is not None
            else None
        )
        last_assistant_reply: Optional[str] = None
        for item in reversed(history_rows):
            row_pid = str(item.get("persona_id") or "").strip()
            if row_pid and row_pid != persona_id:
                continue
            ch = str(item.get("channel") or "").strip().lower()
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            legacy_src = str(meta.get("legacy_source") or "").strip().lower()
            if ch in {"proactive", "reminder", "system"} or legacy_src in {
                "proactive",
                "reminder",
                "screen_watch",
            }:
                continue
            if str(item.get("role") or "").strip().lower() == "assistant":
                last_assistant_reply = str(item.get("content") or "")
            break
        emotion_state, emotion_debug = self._emotion.process_turn(
            user_id,
            persona_id,
            user_text,
            tz_name=tz_name,
            now=now_utc,
            desktop_offline_hours=desktop_offline_hours,
            desktop_busy_context=desktop_busy_context,
            last_assistant_reply=last_assistant_reply,
        )

        return {
            "user_id": user_id,
            "profile": profile,
            "persona_id": persona_id,
            "persona": persona,
            "tz_name": tz_name,
            "now_utc": now_utc,
            "now_local": now_local,
            "user_text": user_text,
            "cutoff_id": cutoff_id,
            "history_rows": history_rows,
            "bucketed_history": bucketed_history,
            "emotion_state": emotion_state,
            "emotion_debug": emotion_debug,
        }

    def _build_dynamic_context(
        self, req: ChatRequest, ctx_data: dict[str, Any]
    ) -> DynamicContext:
        user_id = ctx_data["user_id"]
        persona_id = ctx_data["persona_id"]
        tz_name = ctx_data["tz_name"]
        now_utc = ctx_data["now_utc"]
        now_local = ctx_data["now_local"]
        user_text = ctx_data["user_text"]
        history_rows = ctx_data["history_rows"]
        emotion_state = ctx_data["emotion_state"]

        presence = self._repo.get_presence(user_id)
        stm_cutoff = time_utils.to_iso_utc(now_utc - timedelta(seconds=DEFAULT_STM_TTL_SEC))
        ev_cutoff = time_utils.to_iso_utc(now_utc - timedelta(seconds=DEFAULT_EVENT_TTL_SEC))
        latest_stm = self._repo.get_latest_short_term_memory(user_id, cutoff_iso=stm_cutoff)
        recent_events = self._repo.get_recent_activity_events(
            user_id, cutoff_iso=ev_cutoff, limit=12
        )
        fresh_events = filter_fresh_events(recent_events, now=now_local, timezone=tz_name)
        last_chat = find_last_conversation_message(history_rows, persona_id=persona_id)
        if last_chat is None:
            persona_msgs = self._repo.get_recent_messages(
                user_id,
                limit=8,
                persona_id=persona_id,
                after_id=int(ctx_data.get("cutoff_id") or 0),
            )
            last_chat = find_last_conversation_message(persona_msgs, persona_id=persona_id)

        user_mood = EmotionService.detect_user_mood(user_text)
        life_state = self._life.get_state(user_id, persona_id)
        if ctx_data["profile"].get("memory_enabled", True):
            recalled = self._memory.recall_memories(
                user_id,
                persona_id,
                user_text or "最近对话",
                top_k=5,
                include_core=False,
                reinforce=True,
                now=now_utc,
            )
        else:
            recalled = []
        desktop_block = (
            self._desktop.format_context_block(user_id, now=now_utc)
            if self._desktop is not None
            else ""
        )
        desktop_scene = (
            self._desktop.get_active_scene(user_id, now=now_utc)
            if self._desktop is not None
            else None
        )
        latest_event = fresh_events[-1] if fresh_events else None
        if desktop_scene:
            active_scene = desktop_scene
        elif latest_event is not None:
            active_scene = classify_scene(
                str(latest_event.get("event_type") or ""),
                str(latest_event.get("process_name") or ""),
                str(latest_event.get("window_title") or ""),
                latest_event.get("payload") if isinstance(latest_event.get("payload"), dict) else None,
            )
        elif (req.channel or "").strip() == "lingyuan_study":
            active_scene = "studying"
        else:
            active_scene = "general"
        habitat_snap = self._habitat.sense(
            user_id,
            active_scene=active_scene,
            latest_event=latest_event,
            now=now_utc,
        )
        cyber_parts = [
            self._habitat.format_habitat_context(habitat_snap),
            self._inner_mind.format_inner_mind_context(
                user_id,
                persona_id,
                active_scene=active_scene,
                latest_event=latest_event,
                now=now_utc,
            ),
        ]

        return DynamicContext(
            time_context=build_time_awareness_block(
                now_local,
                presence,
                last_chat,
                latest_stm,
                timezone=tz_name,
            ),
            time_gap_context=format_time_gap_block(
                now_local,
                last_chat,
                timezone=tz_name,
            ),
            life_context=self._life.format_life_context_block(
                life_state,
                now_local=now_local,
                tz_name=tz_name,
            ),
            emotion_context=str(
                ctx_data["emotion_debug"].get("profile_text")
                or self._emotion.format_emotion_context_block(emotion_state, now_local)
            ),
            empathy_context=EmotionService.format_user_empathy_block(user_mood),
            activity_context=format_activity_digest(
                fresh_events, timezone=tz_name, max_items=6, now=now_local
            ),
            memory_context=self._memory.format_memory_context_block(
                recalled, tz_name=tz_name, now=now_utc
            ),
            desktop_context=desktop_block,
            bond_context=self._bond.format_bond_context_block(
                user_id, persona_id, now=now_utc
            ),
            cyber_context="\n\n".join(p for p in cyber_parts if p),
            online_devices_context=self._bus.devices.format_online_capabilities_context(
                user_id
            ),
            client_context=dict(req.context or {}),
        )

    def _persist_user_turn(self, req: ChatRequest, ctx_data: dict[str, Any]) -> dict[str, Any]:
        # Strictly persist user input & attachment metadata only; NEVER DynamicContext or req.context.
        user_text = ctx_data["user_text"]
        if not user_text and req.images:
            user_text = "（发送了图片）"
        meta: dict[str, Any] = {}
        if req.images:
            meta["attachments"] = [
                {
                    "type": "image",
                    "mime_type": img.mime_type,
                    "filename": img.filename,
                }
                for img in req.images
            ]
        return self._repo.add_message(
            user_id=ctx_data["user_id"],
            persona_id=ctx_data["persona_id"],
            channel=req.channel or "web",
            role="user",
            content=user_text,
            meta=meta,
            created_at=time_utils.to_iso_utc(ctx_data["now_utc"]),
        )

    def _schedule_post_chat(
        self,
        *,
        ctx_data: dict[str, Any],
        reply_text: str,
    ) -> None:
        user_id = ctx_data["user_id"]
        persona = ctx_data["persona"]
        persona_id = ctx_data["persona_id"]
        tz_name = ctx_data["tz_name"]
        user_text = ctx_data["user_text"]
        history_rows = ctx_data["history_rows"]

        async def _post_chat_job() -> None:
            try:
                now_utc = time_utils.now_utc()
                mood = EmotionService.detect_user_mood(user_text)
                self._bond.record_chat_interaction(
                    user_id,
                    persona_id,
                    user_text,
                    user_mood=mood,
                    now=now_utc,
                )
                if self._memory.should_extract_after_chat(user_id, persona_id, user_text=user_text):
                    await self._memory.extract_from_recent_chat(
                        user_id, persona, is_background=True
                    )
                await self._inner_mind.appraise_chat_exchange(
                    user_id,
                    persona,
                    user_text=user_text,
                    assistant_reply=reply_text,
                    recent_history=history_rows[-6:],
                    is_background=True,
                    now=now_utc,
                )
                await self._bond.maybe_generate_auto_letter(
                    user_id,
                    persona,
                    user_mood=mood,
                    is_background=True,
                    now=now_utc,
                )
            except Exception:
                _LOGGER.exception("Post-chat background task failed for user %s", user_id)

        self._tasks.spawn(
            _post_chat_job(),
            key=f"post_chat:{user_id}:{persona_id}",
            name=f"post_chat:{user_id}",
        )

    async def _maybe_handle_pending_approval(
        self, req: ChatRequest, ctx_data: dict[str, Any]
    ) -> Optional[ChatResponse]:
        user_id = ctx_data["user_id"]
        user_text = ctx_data["user_text"]
        decision = parse_confirmation_intent(user_text)
        if decision is None:
            return None

        pending = self._repo.get_latest_pending_approval(user_id)
        if not pending:
            return None

        self._persist_user_turn(req, ctx_data)
        tool_ctx = ToolContext(
            user_id=user_id,
            channel=req.channel or "web",
            persona_id=ctx_data["persona_id"],
            config=self._config,
            repo=self._repo,
            bus=self._bus,
        )
        res = await self._tools.resolve_approval(int(pending["id"]), decision, tool_ctx)
        if not decision:
            reply_text = f"好，那我就不执行「{pending.get('summary') or pending.get('tool_name')}」了。"
            action = ActionEnum.NEUTRAL
            trace = [
                ToolTraceItem(
                    tool=str(pending.get("tool_name") or ""),
                    status="rejected",
                    summary=str(pending.get("summary") or ""),
                )
            ]
        elif res.get("ok"):
            reply_text = f"已经帮你确认并执行好啦：{res.get('message') or pending.get('summary') or '完成'}"
            action = ActionEnum.HAPPY
            trace = [
                ToolTraceItem(
                    tool=str(pending.get("tool_name") or ""),
                    status="approved_ok",
                    summary=str(res.get("message") or ""),
                )
            ]
        else:
            reply_text = f"确认执行时遇到一点状况：{res.get('error') or res.get('message') or '执行失败'}"
            action = ActionEnum.THINKING
            trace = [
                ToolTraceItem(
                    tool=str(pending.get("tool_name") or ""),
                    status="approved_error",
                    summary=str(res.get("error") or ""),
                )
            ]

        assistant_msg = self._repo.add_message(
            user_id=user_id,
            persona_id=ctx_data["persona_id"],
            channel=req.channel or "web",
            role="assistant",
            content=reply_text,
            action=action.value,
            meta={"tool_trace": [t.model_dump() for t in trace]},
        )
        return ChatResponse(
            ok=True,
            reply=reply_text,
            action=action,
            emotion=ctx_data["emotion_state"],
            emotion_debug=ctx_data["emotion_debug"],
            tool_trace=trace,
            message_id=assistant_msg.get("id"),
        )

    async def handle_chat(self, req: ChatRequest) -> ChatResponse:
        """Process a synchronous chat request under a per-user lock and fire background updates."""
        async with self.get_user_lock(req.user_id):
            ctx_data = self._prepare_turn(req)
            approval_resp = await self._maybe_handle_pending_approval(req, ctx_data)
            if approval_resp is not None:
                return approval_resp

            user_id = ctx_data["user_id"]
            persona = ctx_data["persona"]
            persona_id = ctx_data["persona_id"]
            tz_name = ctx_data["tz_name"]
            emotion_state = ctx_data["emotion_state"]

            dyn = self._build_dynamic_context(req, ctx_data)
            images = [
                {"mime_type": img.mime_type, "data_b64": img.data_b64}
                for img in req.images
                if img.data_b64
            ]
            messages = build_chat_messages(
                persona,
                ctx_data["bucketed_history"],
                ctx_data["user_text"],
                dynamic_context=dyn,
                user_images=images or None,
                timezone=tz_name,
            )

            # Persist user message AFTER reading history so current turn is not duplicated.
            self._persist_user_turn(req, ctx_data)

            tool_ctx = ToolContext(
                user_id=user_id,
                channel=req.channel or "web",
                persona_id=ctx_data["persona_id"],
                config=self._config,
                repo=self._repo,
                bus=self._bus,
            )
            tool_schemas = self._tools.export_openai_schemas()

            async def _exec_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
                return await self._tools.execute_tool(name, args, tool_ctx)

            base_max_tokens = max(
                16,
                int(getattr(self._config, "llm_max_tokens", DEFAULT_CHAT_MAX_TOKENS) or DEFAULT_CHAT_MAX_TOKENS),
            )
            chat_max_tokens = resolve_chat_max_tokens(
                ctx_data["user_text"],
                has_images=bool(images),
                configured_max_tokens=base_max_tokens,
            )

            result = await self._llm.complete_with_tools(
                messages,
                tools=tool_schemas or None,
                tool_executor=_exec_tool,
                user_id=user_id,
                channel=req.channel or "web",
                source="chat",
                fallback_emotion_label=str(emotion_state.get("emotion_label") or ""),
                is_background=False,
                max_tokens=chat_max_tokens,
                post_tool_max_tokens=base_max_tokens,
            )

            reply_text = str(result.get("reply") or "").strip()
            action_val = str(result.get("action") or ActionEnum.NEUTRAL.value)
            try:
                action_enum = ActionEnum(action_val)
            except ValueError:
                action_enum = ActionEnum.NEUTRAL

            raw_trace = result.get("tool_trace") or []
            trace_items = [
                ToolTraceItem(
                    tool=str(item.get("tool") or item.get("name") or ""),
                    status=str(item.get("status") or ""),
                    summary=str(item.get("summary") or ""),
                )
                for item in raw_trace
                if isinstance(item, dict)
            ]
            raw_approvals = result.get("pending_approvals") or []
            approval_items = [
                PendingApprovalItem(
                    id=int(item.get("id") or 0),
                    tool_name=str(item.get("tool_name") or ""),
                    target_device_id=str(item.get("target_device_id") or ""),
                    summary=str(item.get("summary") or ""),
                    status=str(item.get("status") or "pending"),
                )
                for item in raw_approvals
                if isinstance(item, dict) and item.get("id")
            ]
            attachments = list(result.get("attachments") or [])

            assistant_msg = self._repo.add_message(
                user_id=user_id,
                persona_id=persona_id,
                channel=req.channel or "web",
                role="assistant",
                content=reply_text,
                action=action_enum.value,
                meta={
                    "tool_trace": [t.model_dump() for t in trace_items],
                    "attachments": attachments,
                },
            )
            voice_hint = self._mutter.decide_voice_reply(
                user_id=user_id,
                channel=req.channel or "web",
                user_text=ctx_data["user_text"],
                reply_text=reply_text,
                input_is_voice=req.input_is_voice,
                emotion_label=str(emotion_state.get("emotion_label") or ""),
                action=action_enum.value,
            )

            self._schedule_post_chat(ctx_data=ctx_data, reply_text=reply_text)
            return ChatResponse(
                ok=True,
                reply=reply_text,
                action=action_enum,
                emotion=emotion_state,
                emotion_debug=ctx_data["emotion_debug"],
                voice_hint=voice_hint,
                attachments=attachments,
                pending_approvals=approval_items,
                tool_trace=trace_items,
                message_id=assistant_msg.get("id"),
                usage=dict(result.get("usage") or {}),
            )

    async def handle_chat_stream(self, req: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Stream SSE events (`tool`/`action`/`delta`/`done`) under a per-user lock."""
        async with self.get_user_lock(req.user_id):
            ctx_data = self._prepare_turn(req)
            approval_resp = await self._maybe_handle_pending_approval(req, ctx_data)
            if approval_resp is not None:
                yield {"event": "action", "data": {"action": approval_resp.action.value}}
                if approval_resp.reply:
                    yield {"event": "delta", "data": {"text": approval_resp.reply}}
                yield {"event": "done", "data": approval_resp.model_dump(mode="json")}
                return

            user_id = ctx_data["user_id"]
            persona = ctx_data["persona"]
            persona_id = ctx_data["persona_id"]
            tz_name = ctx_data["tz_name"]
            emotion_state = ctx_data["emotion_state"]

            dyn = self._build_dynamic_context(req, ctx_data)
            images = [
                {"mime_type": img.mime_type, "data_b64": img.data_b64}
                for img in req.images
                if img.data_b64
            ]
            messages = build_chat_messages(
                persona,
                ctx_data["bucketed_history"],
                ctx_data["user_text"],
                dynamic_context=dyn,
                user_images=images or None,
                timezone=tz_name,
            )
            self._persist_user_turn(req, ctx_data)

            tool_ctx = ToolContext(
                user_id=user_id,
                channel=req.channel or "web",
                persona_id=ctx_data["persona_id"],
                config=self._config,
                repo=self._repo,
                bus=self._bus,
            )
            tool_schemas = self._tools.export_openai_schemas()

            async def _exec_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
                return await self._tools.execute_tool(name, args, tool_ctx)

            base_max_tokens = max(
                16,
                int(getattr(self._config, "llm_max_tokens", DEFAULT_CHAT_MAX_TOKENS) or DEFAULT_CHAT_MAX_TOKENS),
            )
            chat_max_tokens = resolve_chat_max_tokens(
                ctx_data["user_text"],
                has_images=bool(images),
                configured_max_tokens=base_max_tokens,
            )

            async for chunk in self._llm.stream_with_tools(
                messages,
                tools=tool_schemas or None,
                tool_executor=_exec_tool,
                user_id=user_id,
                channel=req.channel or "web",
                source="chat",
                fallback_emotion_label=str(emotion_state.get("emotion_label") or ""),
                is_background=False,
                max_tokens=chat_max_tokens,
                post_tool_max_tokens=base_max_tokens,
            ):
                ev_type = chunk.get("event")
                if ev_type != "done":
                    yield chunk
                    continue

                done_data = dict(chunk.get("data") or {})
                reply_text = str(done_data.get("reply") or "").strip()
                action_val = str(done_data.get("action") or ActionEnum.NEUTRAL.value)
                attachments = list(done_data.get("attachments") or [])
                tool_trace = list(done_data.get("tool_trace") or [])
                assistant_msg = self._repo.add_message(
                    user_id=user_id,
                    persona_id=persona_id,
                    channel=req.channel or "web",
                    role="assistant",
                    content=reply_text,
                    action=action_val,
                    meta={"tool_trace": tool_trace, "attachments": attachments},
                )
                voice_hint = self._mutter.decide_voice_reply(
                    user_id=user_id,
                    channel=req.channel or "web",
                    user_text=ctx_data["user_text"],
                    reply_text=reply_text,
                    input_is_voice=req.input_is_voice,
                    emotion_label=str(emotion_state.get("emotion_label") or ""),
                    action=action_val,
                )
                done_payload = {
                    "ok": True,
                    "reply": reply_text,
                    "action": action_val,
                    "emotion": emotion_state,
                    "emotion_debug": ctx_data["emotion_debug"],
                    "voice_hint": voice_hint,
                    "attachments": attachments,
                    "pending_approvals": list(done_data.get("pending_approvals") or []),
                    "tool_trace": tool_trace,
                    "message_id": assistant_msg.get("id"),
                    "usage": dict(done_data.get("usage") or {}),
                }
                yield {"event": "done", "data": done_payload}
                self._schedule_post_chat(ctx_data=ctx_data, reply_text=reply_text)

    async def handle_event(
        self,
        req: EventRequest,
        *,
        trigger_proactive_inline: bool = False,
    ) -> dict[str, Any]:
        """Ingest external desktop, web study, or IoT telemetry/events."""
        user_id = (req.user_id or "owner").strip() or "owner"
        self._repo.get_or_create_profile(
            user_id,
            default_persona_id=self._config.default_persona_id,
            default_timezone=self._config.timezone,
        )
        now_utc = (time_utils.parse_iso_utc(req.timestamp) if req.timestamp else None) or time_utils.now_utc()
        now_iso = time_utils.to_iso_utc(now_utc)
        payload = dict(req.payload or {})
        ev_type = (req.event_type or "unknown").strip()

        if ev_type == "user_left":
            self._repo.set_away(user_id, timestamp=now_iso)
        elif ev_type == "presence":
            if payload.get("status") == "AWAY" or payload.get("present") is False:
                self._repo.set_away(user_id, timestamp=now_iso)
            else:
                self._repo.set_active(user_id, timestamp=now_iso)
        elif ev_type in (
            "window_heartbeat",
            "user_returned",
            "focus_completed",
            "pomodoro_completed",
            "task_updated",
            "study_milestone",
        ):
            self._repo.set_active(user_id, timestamp=now_iso)

        if req.device_id:
            self._repo.upsert_device(
                user_id,
                req.device_id,
                name=str(payload.get("device_name") or req.device_id),
                device_type=str(payload.get("device_type") or req.channel or "unknown"),
                platform=str(payload.get("platform") or ""),
                status=str(payload.get("status") or "online"),
                current_app=str(payload.get("process_name") or ""),
                window_title=str(payload.get("window_title") or ""),
                battery_pct=payload.get("battery_pct"),
                charging=payload.get("charging"),
                network=str(payload.get("network") or ""),
                location_hint=str(payload.get("location_hint") or ""),
                meta=payload,
            )

        proc = str(payload.get("process_name") or "")
        title = str(
            payload.get("window_title")
            or payload.get("task_title")
            or payload.get("title")
            or ""
        )
        scene = classify_scene(ev_type, proc, title, payload)

        event_row = self._repo.log_activity_event(
            user_id,
            event_type=ev_type,
            channel=req.channel or "unknown",
            device_id=req.device_id or "",
            process_name=proc,
            window_title=title,
            payload=payload,
            timestamp=now_iso,
        )
        habitat_snap = self._habitat.sense(
            user_id,
            active_scene=scene,
            latest_event={"event_type": ev_type, "payload": payload},
            now=now_utc,
        )

        proactive_result: dict[str, Any] = {"scheduled": False}
        if trigger_proactive_inline:
            proactive_result = await self._proactive.on_event(
                user_id,
                ev_type,
                payload,
                channel=req.channel or "unknown",
                device_id=req.device_id or "",
                now=now_utc,
            )
        else:
            self._tasks.spawn(
                self._proactive.on_event(
                    user_id,
                    ev_type,
                    payload,
                    channel=req.channel or "unknown",
                    device_id=req.device_id or "",
                    now=now_utc,
                ),
                key=f"proactive_event:{user_id}:{ev_type}",
                name=f"proactive_event:{user_id}",
            )
            proactive_result = {"scheduled": True}

        return {
            "ok": True,
            "event_id": event_row.get("id"),
            "scene": scene,
            "habitat": habitat_snap,
            "proactive": proactive_result,
        }
