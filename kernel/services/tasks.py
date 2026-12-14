"""Managed asyncio background task tracker with per-key deduplication and graceful shutdown."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any, Optional

_LOGGER = logging.getLogger(__name__)


class BackgroundTaskManager:
    """Track fire-and-forget post-chat tasks so none leak or go uncollected on shutdown."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[Any]] = set()
        self._keyed_tasks: dict[str, asyncio.Task[Any]] = {}

    def spawn(
        self,
        coro: Coroutine[Any, Any, Any],
        *,
        key: Optional[str] = None,
        name: str = "",
    ) -> Optional[asyncio.Task[Any]]:
        if key is not None:
            existing = self._keyed_tasks.get(key)
            if existing is not None and not existing.done():
                coro.close()
                return None

        async def _runner() -> Any:
            try:
                return await coro
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOGGER.exception("Managed background task %s failed", name or key or "task")
                return None

        task = asyncio.create_task(_runner(), name=name or key or None)
        self._tasks.add(task)
        if key is not None:
            self._keyed_tasks[key] = task

        def _cleanup(done_task: asyncio.Task[Any]) -> None:
            self._tasks.discard(done_task)
            if key is not None and self._keyed_tasks.get(key) is done_task:
                self._keyed_tasks.pop(key, None)

        task.add_done_callback(_cleanup)
        return task

    def pending_count(self) -> int:
        return sum(1 for t in self._tasks if not t.done())

    async def wait_all(self, timeout: float = 5.0) -> None:
        pending = [t for t in self._tasks if not t.done()]
        if not pending:
            return
        await asyncio.wait(pending, timeout=max(0.05, float(timeout)))

    async def shutdown(self, timeout: float = 5.0) -> None:
        pending = [t for t in self._tasks if not t.done()]
        if not pending:
            return
        _, still_pending = await asyncio.wait(pending, timeout=max(0.05, float(timeout)))
        for task in still_pending:
            task.cancel()
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)
