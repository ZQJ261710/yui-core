"""FastAPI HTTP and WebSocket routers for the Yui-Core v2 headless kernel."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from starlette.requests import HTTPConnection

from kernel.routes.audio import router as audio_router
from kernel.routes.chat import router as chat_router
from kernel.routes.memory import router as memory_router
from kernel.routes.perception import router as perception_router
from kernel.routes.reminders import router as reminders_router
from kernel.routes.state import router as state_router
from kernel.routes.usage import router as usage_router
from kernel.routes.ws import router as ws_router


def get_runtime(conn: HTTPConnection) -> Any:
    runtime = getattr(conn.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Kernel runtime not initialized")
    return runtime


__all__ = [
    "audio_router",
    "chat_router",
    "get_runtime",
    "memory_router",
    "perception_router",
    "reminders_router",
    "state_router",
    "usage_router",
    "ws_router",
]
