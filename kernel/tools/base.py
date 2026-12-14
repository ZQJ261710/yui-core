"""Tool abstractions, invocation context, and plugin helper base classes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.schemas import RiskLevel
from kernel.storage.repositories import KernelRepository


@dataclass(slots=True)
class ToolContext:
    user_id: str
    channel: str
    persona_id: str
    repo: KernelRepository
    bus: EventBus
    config: KernelConfig
    timeout_sec: float = 20.0


class BaseTool(ABC):
    """Abstract base class for kernel built-ins and Layer-1 cloud plugins."""

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
    risk: RiskLevel = RiskLevel.SAFE
    group: str = "general"
    timeout_sec: float = 15.0

    def summarize(self, args: dict[str, Any]) -> str:
        return self.name

    def resolve_risk(self, args: dict[str, Any], ctx: ToolContext) -> RiskLevel:
        return self.risk

    def target_device_id(self, args: dict[str, Any]) -> str:
        return ""

    @abstractmethod
    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        """Execute the tool asynchronously and return a JSON-serializable dict."""

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class FunctionTool(BaseTool):
    """Wrap an async callable as a BaseTool for concise plugin definitions."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[[dict[str, Any], ToolContext], Awaitable[dict[str, Any]]],
        risk: RiskLevel = RiskLevel.SAFE,
        group: str = "plugin",
        timeout_sec: float = 15.0,
        summarizer: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters
        self._handler = handler
        self.risk = risk
        self.group = group
        self.timeout_sec = timeout_sec
        self._summarizer = summarizer

    def summarize(self, args: dict[str, Any]) -> str:
        if self._summarizer is not None:
            return self._summarizer(args)
        return self.name

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        return await self._handler(args, ctx)
