"""Kernel-native built-in tools: fixed Layer-2 device router and internal reminders."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from typing import Any, Optional

from kernel import time_utils
from kernel.schemas import RiskLevel
from kernel.tools.base import BaseTool, ToolContext
from kernel.tools.registry import ToolRegistry

_TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"
_REPEAT_RULES = ("none", "daily", "weekdays", "weekly")
_VALID_MEMORY_CATEGORIES = frozenset(
    {"preference", "event", "promise", "relationship", "fact"}
)


def _normalize_memory_tags(raw_tags: Any, raw_keywords: Any = None) -> list[str]:
    source = raw_tags if raw_tags is not None else raw_keywords
    if isinstance(source, list):
        items = [str(x).strip() for x in source if str(x).strip()]
    elif isinstance(source, str):
        items = [x.strip() for x in re.split(r"[,，\s]+", source) if x.strip()]
    else:
        items = []
    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        low = item.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(item)
    return deduped[:10]


def _memory_tokens(text: str) -> set[str]:
    if not text:
        return set()
    low = text.lower()
    tokens: set[str] = set(re.findall(r"[a-z0-9_+#.-]{2,}", low))
    for seg in re.findall(r"[\u4e00-\u9fff]+", low):
        if len(seg) == 1:
            tokens.add(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.add(seg[i : i + 2])
            if len(seg) <= 3:
                tokens.add(seg)
    return tokens


def _find_duplicate_memory(
    new_text: str, existing_items: list[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    norm_new = re.sub(r"\s+", "", new_text.lower())
    new_tokens = _memory_tokens(new_text)
    for item in existing_items:
        old_content = str(item.get("content") or "")
        norm_old = re.sub(r"\s+", "", old_content.lower())
        if norm_new == norm_old:
            return item
        old_tokens = _memory_tokens(old_content)
        if new_tokens and old_tokens:
            jaccard = len(new_tokens & old_tokens) / max(1, len(new_tokens | old_tokens))
            if jaccard >= 0.78:
                return item
    return None


def _parse_due_at(
    due_at: str = "",
    delay_minutes: Any = None,
    *,
    now: datetime,
) -> datetime:
    base_now = now.replace(tzinfo=None, microsecond=0)
    if delay_minutes is not None:
        try:
            minutes = float(delay_minutes)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("delay_minutes must be finite and in (0, 525600]") from exc
        if not math.isfinite(minutes) or not 0 < minutes <= 525600:
            raise ValueError("delay_minutes must be finite and in (0, 525600]")
        return base_now + timedelta(minutes=minutes)

    raw_due = (due_at or "").strip()
    for fmt in (_TIMESTAMP_FMT, "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(raw_due, fmt)
        except ValueError:
            continue
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            due_time = datetime.strptime(raw_due, fmt).time()
        except ValueError:
            continue
        due = datetime.combine(base_now.date(), due_time)
        return due if due > base_now else due + timedelta(days=1)
    raise ValueError("due_at must be YYYY-MM-DD HH:MM or HH:MM")


class InvokeDeviceActionTool(BaseTool):
    """Fixed router tool dispatching actions to dynamically registered WS devices."""

    name = "invoke_device_action"
    group = "device_rpc"
    risk = RiskLevel.SAFE
    timeout_sec = 35.0
    description = (
        "向当前在线的外部设备或客户端节点下发能力调用。"
        "仅可调用尾部【当前在线设备与动态能力】中明确列出的 device_id 与 capability。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "device_id": {"type": "string", "description": "目标在线设备的 device_id"},
            "capability": {"type": "string", "description": "该设备声明的能力名称"},
            "arguments": {
                "type": "object",
                "description": "传递给该能力的参数对象",
                "additionalProperties": True,
            },
        },
        "required": ["device_id", "capability"],
    }

    def target_device_id(self, args: dict[str, Any]) -> str:
        return str(args.get("device_id") or "").strip()

    def summarize(self, args: dict[str, Any]) -> str:
        dev = self.target_device_id(args) or "device"
        cap = str(args.get("capability") or "").strip() or "action"
        return f"设备指令：{dev}.{cap}"

    def resolve_risk(self, args: dict[str, Any], ctx: ToolContext) -> RiskLevel:
        device_id = self.target_device_id(args)
        capability = str(args.get("capability") or "").strip()
        spec = ctx.bus.devices.get_capability(ctx.user_id, device_id, capability)
        if spec is None:
            return RiskLevel.SAFE
        return spec.risk

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        device_id = self.target_device_id(args)
        capability = str(args.get("capability") or "").strip()
        arguments = args.get("arguments")
        if arguments is not None and not isinstance(arguments, dict):
            return {"ok": False, "error": "arguments must be an object"}
        return await ctx.bus.devices.invoke_device_action(
            ctx.user_id,
            device_id,
            capability,
            arguments or {},
            timeout_sec=ctx.config.device_rpc_timeout_sec,
        )


class CreateReminderTool(BaseTool):
    name = "yui_create_reminder"
    group = "system"
    risk = RiskLevel.SAFE
    timeout_sec = 5.0
    description = "为用户设置提醒。请提供 delay_minutes（延迟分钟数）或 due_at（用户本地时间）。"
    parameters = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "delay_minutes": {"type": "number"},
            "due_at": {"type": "string", "description": "本地时间 YYYY-MM-DD HH:MM 或 HH:MM"},
            "repeat_rule": {
                "type": "string",
                "enum": ["none", "daily", "weekdays", "weekly"],
                "default": "none",
            },
            "note": {"type": "string"},
        },
        "required": ["title"],
    }

    def summarize(self, args: dict[str, Any]) -> str:
        return f"设置提醒：{str(args.get('title') or '').strip()}"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        profile = ctx.repo.get_or_create_profile(
            ctx.user_id,
            default_persona_id=ctx.config.default_persona_id,
            default_timezone=ctx.config.timezone,
        )
        tz_name = profile.get("timezone") or ctx.config.timezone
        now_local = time_utils.now_in_tz(tz_name)
        due_dt = _parse_due_at(
            str(args.get("due_at") or ""),
            args.get("delay_minutes"),
            now=now_local,
        )
        repeat_rule = str(args.get("repeat_rule") or "none").strip().lower()
        if repeat_rule not in _REPEAT_RULES:
            return {"ok": False, "error": f"Invalid repeat_rule: {repeat_rule}"}
        row = ctx.repo.create_reminder(
            ctx.user_id,
            title=str(args.get("title") or ""),
            due_at=due_dt.strftime(_TIMESTAMP_FMT),
            repeat_rule=repeat_rule,
            note=str(args.get("note") or ""),
            channel=ctx.channel or "all",
            source="chat",
            created_at=now_local.replace(tzinfo=None, microsecond=0).strftime(_TIMESTAMP_FMT),
        )
        return {"ok": True, "reminder": row}


class ListRemindersTool(BaseTool):
    name = "yui_list_reminders"
    group = "system"
    risk = RiskLevel.SAFE
    timeout_sec = 5.0
    description = "按状态列出当前用户的提醒，默认列出待触发的提醒。"
    parameters = {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["pending", "fired", "cancelled", "all"],
                "default": "pending",
            }
        },
        "required": [],
    }

    def summarize(self, args: dict[str, Any]) -> str:
        return "查看提醒"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        status = str(args.get("status") or "pending").strip().lower()
        reminders = ctx.repo.list_reminders(ctx.user_id, status=status)
        return {"ok": True, "reminders": reminders}


class CancelReminderTool(BaseTool):
    name = "yui_cancel_reminder"
    group = "system"
    risk = RiskLevel.SAFE
    timeout_sec = 5.0
    description = "按提醒 ID 取消当前用户的提醒。"
    parameters = {
        "type": "object",
        "properties": {"reminder_id": {"type": "integer"}},
        "required": ["reminder_id"],
    }

    def summarize(self, args: dict[str, Any]) -> str:
        return f"取消提醒 #{args.get('reminder_id', '')}"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        try:
            rid = int(args["reminder_id"])
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "error": "Invalid reminder_id"}
        row = ctx.repo.cancel_reminder(ctx.user_id, rid)
        if row is None:
            return {"ok": False, "error": f"Reminder #{rid} not found"}
        return {"ok": True, "reminder": row}


class SaveMemoryTool(BaseTool):
    """Save or deduplicate a long-term user memory into SQLite + FTS5."""

    name = "yui_save_memory"
    group = "memory"
    risk = RiskLevel.SAFE
    timeout_sec = 5.0
    description = (
        "保存一条值得长期记住的用户偏好、习惯、约定或事实。"
        "若已有高度相似记忆会自动去重合并标签与重要性。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "清晰简练的一句话长期记忆内容"},
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "可选标签或关键词列表，便于后续检索",
            },
            "category": {
                "type": "string",
                "enum": ["preference", "event", "promise", "relationship", "fact"],
                "default": "fact",
            },
            "importance": {
                "type": "number",
                "description": "重要程度 0.1~1.0，默认 0.75",
                "default": 0.75,
            },
            "pinned": {
                "type": "boolean",
                "description": "是否为核心常驻记忆，默认 false",
                "default": False,
            },
        },
        "required": ["content"],
    }

    def summarize(self, args: dict[str, Any]) -> str:
        return f"保存记忆：{str(args.get('content') or '').strip()[:30]}"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        clean = str(args.get("content") or "").strip()
        if not clean:
            return {"ok": False, "error": "content must not be empty"}

        raw_cat = str(args.get("category") or "fact").strip().lower()
        category = raw_cat if raw_cat in _VALID_MEMORY_CATEGORIES else "fact"

        try:
            imp_val = float(args.get("importance", 0.75))
            if not math.isfinite(imp_val):
                imp_val = 0.75
        except (TypeError, ValueError, OverflowError):
            imp_val = 0.75
        importance = round(min(1.0, max(0.1, imp_val)), 2)

        pinned = bool(args.get("pinned", False))
        tags_list = _normalize_memory_tags(args.get("tags"), args.get("keywords"))
        persona_id = (ctx.persona_id or "").strip() or ctx.config.default_persona_id

        candidates = ctx.repo.search_memories_fts(
            ctx.user_id,
            clean,
            persona_id=persona_id,
            statuses=("active", "pinned"),
            limit=8,
        )
        if not candidates:
            candidates = [
                m
                for m in ctx.repo.list_memories(ctx.user_id, persona_id=persona_id)
                if m.get("status") in ("active", "pinned")
            ][:20]

        dup = _find_duplicate_memory(clean, candidates)
        if dup is not None:
            existing_tags = _normalize_memory_tags(dup.get("keywords"))
            merged_tags = _normalize_memory_tags(existing_tags + tags_list)
            new_importance = round(max(float(dup.get("importance") or 0.6), importance), 2)
            cur_status = str(dup.get("status") or "active")
            new_status = "pinned" if (pinned or cur_status == "pinned") else cur_status
            cur_strength = float(dup.get("strength") or 1.0)
            new_strength = max(1.5, cur_strength) if new_status == "pinned" else cur_strength
            updated = ctx.repo.update_memory(
                ctx.user_id,
                int(dup["id"]),
                persona_id=persona_id,
                keywords=",".join(merged_tags),
                importance=new_importance,
                status=new_status,
                strength=new_strength,
            )
            return {
                "ok": True,
                "deduplicated": True,
                "memory": updated or dup,
            }

        created = ctx.repo.create_memory(
            ctx.user_id,
            persona_id,
            content=clean,
            category=category,
            keywords=",".join(tags_list),
            importance=importance,
            strength=1.5 if pinned else 1.0,
            status="pinned" if pinned else "active",
        )
        return {"ok": True, "deduplicated": False, "memory": created}


class SearchMemoryTool(BaseTool):
    """Search user-isolated long-term memories using SQLite FTS5 trigram BM25."""

    name = "yui_search_memory"
    group = "memory"
    risk = RiskLevel.SAFE
    timeout_sec = 5.0
    description = (
        "按关键词或模糊描述检索当前用户的长期记忆（支持中文、英文及混合模糊检索）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "要检索的关键词或主题描述"},
            "limit": {
                "type": "integer",
                "description": "最多返回条数 (1~15)，默认 5",
                "default": 5,
            },
            "include_archived": {
                "type": "boolean",
                "description": "是否包含已归档记忆，默认 false",
                "default": False,
            },
        },
        "required": ["query"],
    }

    def summarize(self, args: dict[str, Any]) -> str:
        return f"检索记忆：{str(args.get('query') or '').strip()[:30]}"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "query must not be empty"}
        try:
            raw_limit = int(args.get("limit") or 5)
        except (TypeError, ValueError):
            raw_limit = 5
        safe_limit = max(1, min(15, raw_limit))
        include_archived = bool(args.get("include_archived", False))
        statuses = (
            ("active", "pinned", "archived")
            if include_archived
            else ("active", "pinned")
        )
        persona_id = (ctx.persona_id or "").strip() or ctx.config.default_persona_id

        rows = ctx.repo.search_memories_fts(
            ctx.user_id,
            query,
            persona_id=persona_id,
            statuses=statuses,
            limit=safe_limit,
        )
        formatted = [
            {
                "id": r["id"],
                "category": r["category"],
                "content": r["content"],
                "keywords": r.get("keywords") or "",
                "status": r["status"],
                "importance": r["importance"],
                "created_at": r["created_at"],
                "match_source": r.get("match_source"),
            }
            for r in rows
        ]
        return {"ok": True, "count": len(formatted), "memories": formatted}


def register_builtin_tools(registry: ToolRegistry) -> None:
    """Register kernel-native fixed tools into the registry."""
    registry.register(InvokeDeviceActionTool())
    registry.register(CreateReminderTool())
    registry.register(ListRemindersTool())
    registry.register(CancelReminderTool())
    registry.register(SaveMemoryTool())
    registry.register(SearchMemoryTool())
