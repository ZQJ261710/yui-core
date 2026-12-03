"""In-process events with a bounded history."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from threading import RLock
from typing import Any

from brain import time_utils


@dataclass(slots=True)
class CyberEvent:
    kind: str
    payload: dict[str, Any]
    source: str = "system"
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "payload": self.payload,
            "source": self.source,
            "created_at": self.created_at,
        }


class EventBus:
    """Dispatch events synchronously to exact and wildcard subscribers."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._events: deque[CyberEvent] = deque(maxlen=100)
        self._subscribers: dict[str, dict[object, Callable[[CyberEvent], None]]] = {}

    def subscribe(self, kind: str, callback: Callable[[CyberEvent], None]) -> Callable[[], None]:
        """Register a callback and return an idempotent unsubscribe function."""
        token = object()
        with self._lock:
            subscribers = self._subscribers.setdefault(kind, {})
            subscribers[token] = callback

        def unsubscribe() -> None:
            with self._lock:
                subscribers.pop(token, None)
                if not subscribers and self._subscribers.get(kind) is subscribers:
                    del self._subscribers[kind]

        return unsubscribe

    def publish(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        source: str = "system",
        created_at: str = "",
    ) -> CyberEvent:
        """Record an event and deliver it to matching subscribers."""
        with self._lock:
            event = CyberEvent(
                kind=kind,
                payload=payload if payload is not None else {},
                source=source,
                created_at=created_at or time_utils.now_local().strftime("%Y-%m-%d %H:%M:%S"),
            )
            self._events.append(event)
            callbacks = list(self._subscribers.get(kind, {}).values())
            if kind != "*":
                callbacks.extend(self._subscribers.get("*", {}).values())

        for callback in callbacks:
            try:
                callback(event)
            except Exception:
                pass
        return event

    def recent(self, limit: int = 30, kind: str | None = None) -> list[dict[str, Any]]:
        """Return matching events in most-recent-first order."""
        with self._lock:
            events = (event for event in reversed(self._events) if kind is None or event.kind == kind)
            return [event.to_dict() for event in islice(events, min(max(limit, 0), len(self._events)))]

    def clear(self) -> None:
        """Clear the history while keeping subscriptions active."""
        with self._lock:
            self._events.clear()


event_bus = EventBus()
