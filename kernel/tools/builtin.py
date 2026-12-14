"""Kernel-native built-in tools: fixed Layer-2 device router and internal reminders."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

from kernel import time_utils
from kernel.schemas import RiskLevel
from kernel.tools.base import BaseTool, ToolContext
from kernel.tools.registry import ToolRegistry

_TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"
_REPEAT_RULES = ("none", "daily", "weekdays", "weekly")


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


def register_builtin_tools(registry: ToolRegistry) -> None:
    """Register kernel-native fixed tools into the registry."""
    registry.register(InvokeDeviceActionTool())
    registry.register(CreateReminderTool())
    registry.register(ListRemindersTool())
    registry.register(CancelReminderTool())
