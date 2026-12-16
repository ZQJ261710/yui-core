"""Shared per-user asyncio lock pool for serializing stateful turns across services."""

from __future__ import annotations

import asyncio
import weakref


class UserLockManager:
    """Maintain weak-referenced per-user asyncio.Lock instances shared across runtime services."""

    def __init__(self) -> None:
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    def get(self, user_id: str) -> asyncio.Lock:
        """Return the shared asyncio.Lock for user_id without leaking unused entries."""
        clean_user = (user_id or "owner").strip() or "owner"
        lock = self._locks.get(clean_user)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[clean_user] = lock
        return lock
