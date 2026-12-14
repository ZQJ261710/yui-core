"""Deterministic tool registry, timeout guard, and confirmation approval workflow."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional

from kernel.schemas import RiskLevel
from kernel.tools.base import BaseTool, ToolContext

_LOGGER = logging.getLogger(__name__)

APPROVE_TOKENS = {
    "确认",
    "确认执行",
    "同意",
    "执行",
    "批准",
    "好",
    "好的",
    "可以",
    "行",
    "准了",
    "ok",
    "yes",
    "y",
    "!approve",
}

REJECT_TOKENS = {
    "取消",
    "拒绝",
    "算了",
    "不要",
    "不用了",
    "不行",
    "停止",
    "no",
    "n",
    "!deny",
}


def parse_confirmation_intent(user_text: str) -> Optional[str]:
    """Detect short confirmation/rejection replies from chat."""
    clean = re.sub(r"[\s，。！？!?,.\"'`~～]+", "", (user_text or "").strip().lower())
    if not clean:
        return None
    if clean in APPROVE_TOKENS:
        return "approve"
    if clean in REJECT_TOKENS:
        return "reject"
    return None


class ToolRegistry:
    """Thread/async-safe registry exporting statically ordered OpenAI tool schemas."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        name = (tool.name or "").strip()
        if not name:
            raise ValueError("Tool name must not be empty")
        self._tools[name] = tool

    def unregister(self, name: str) -> bool:
        return self._tools.pop((name or "").strip(), None) is not None

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get((name or "").strip())

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def export_openai_schemas(self) -> list[dict[str, Any]]:
        """Export OpenAI tool schemas sorted alphabetically for Prompt Cache stability."""
        return [self._tools[name].to_openai_schema() for name in sorted(self._tools.keys())]

    async def execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        ctx: ToolContext,
        *,
        bypass_approval: bool = False,
    ) -> dict[str, Any]:
        tool = self.get(name)
        if tool is None:
            return {
                "ok": False,
                "status": "error",
                "summary": name,
                "error": f"Unknown tool: {name}",
            }

        clean_args = args if isinstance(args, dict) else {}
        try:
            summary = tool.summarize(clean_args)
        except Exception:
            summary = tool.name

        try:
            effective_risk = tool.resolve_risk(clean_args, ctx)
        except Exception:
            effective_risk = tool.risk

        target_device = ""
        try:
            target_device = tool.target_device_id(clean_args)
        except Exception:
            target_device = ""

        if effective_risk == RiskLevel.CONFIRM and not bypass_approval:
            row = ctx.repo.create_approval(
                ctx.user_id,
                channel=ctx.channel,
                tool_name=tool.name,
                target_device_id=target_device,
                risk=RiskLevel.CONFIRM.value,
                summary=summary,
                args=clean_args,
                status="pending",
                result={"message": "等待用户确认"},
            )
            pending_card = {
                "id": row["id"],
                "tool_name": tool.name,
                "target_device_id": target_device,
                "summary": summary,
                "status": "pending",
            }
            ctx.bus.publish(
                "approval_request",
                pending_card,
                user_id=ctx.user_id,
                channel=ctx.channel,
            )
            return {
                "ok": True,
                "status": "needs_confirmation",
                "approval_id": row["id"],
                "summary": summary,
                "pending_approval": pending_card,
                "message": f"该操作属于高风险动作（{summary}），请等待用户确认后再执行。",
            }

        timeout = max(0.05, min(float(tool.timeout_sec), float(ctx.timeout_sec)))
        try:
            raw_res = await asyncio.wait_for(tool.execute(clean_args, ctx), timeout=timeout)
        except TimeoutError:
            _LOGGER.warning("Tool %s timed out after %.2fs", tool.name, timeout)
            return {
                "ok": False,
                "status": "timeout",
                "summary": summary,
                "error": f"Tool '{tool.name}' timed out after {timeout:.1f}s",
            }
        except Exception as exc:
            _LOGGER.exception("Tool %s execution failed", tool.name)
            return {
                "ok": False,
                "status": "error",
                "summary": summary,
                "error": str(exc),
            }

        res = dict(raw_res) if isinstance(raw_res, dict) else {"value": raw_res}
        ok = bool(res.get("ok", True))
        return {
            **res,
            "ok": ok,
            "status": res.get("status") or ("executed" if ok else "error"),
            "summary": res.get("summary") or summary,
        }

    async def resolve_approval(
        self, approval_id: int, approve: bool, ctx: ToolContext
    ) -> dict[str, Any]:
        ctx.repo.expire_stale_approvals(
            ttl_minutes=ctx.config.approval_ttl_minutes, user_id=ctx.user_id
        )
        row = ctx.repo.get_approval(ctx.user_id, approval_id)
        if row is None:
            raise KeyError(f"Approval #{approval_id} not found")
        if row["status"] != "pending":
            raise ValueError(f"Approval #{approval_id} is '{row['status']}', not pending")

        if not approve:
            updated = ctx.repo.update_approval_status(
                ctx.user_id, approval_id, "rejected", {"rejected": True}
            )
            ctx.bus.publish(
                "approval_resolved",
                {"approval": updated, "approved": False},
                user_id=ctx.user_id,
                channel=ctx.channel,
            )
            return {"ok": True, "approval": updated, "result": {"rejected": True}}

        exec_res = await self.execute_tool(
            row["tool_name"], row["args"], ctx, bypass_approval=True
        )
        final_status = "executed" if exec_res.get("ok") else "error"
        updated = ctx.repo.update_approval_status(
            ctx.user_id, approval_id, final_status, exec_res
        )
        ctx.bus.publish(
            "approval_resolved",
            {"approval": updated, "approved": True, "result": exec_res},
            user_id=ctx.user_id,
            channel=ctx.channel,
        )
        return {"ok": bool(exec_res.get("ok")), "approval": updated, "result": exec_res}
