"""Background LLM circuit breaker: user allowlist, activity window, and daily hard limit."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.storage.repositories import KernelRepository


class BackgroundBudgetGuard:
    """Enforce allowlist, activity recency, and YUI_BG_LLM_DAILY_LIMIT on background LLM calls."""

    def __init__(
        self,
        config: KernelConfig,
        repo: KernelRepository,
        bus: EventBus,
    ) -> None:
        self._config = config
        self._repo = repo
        self._bus = bus

    def is_user_allowed(self, user_id: str) -> bool:
        clean = (user_id or "").strip()
        allowed = self._config.bg_allowed_users
        return "*" in allowed or clean in allowed

    def is_user_recently_active(
        self, user_id: str, *, now_utc: Optional[datetime] = None
    ) -> bool:
        if self._bus.has_online_ws(user_id):
            return True
        hours = self._config.bg_active_window_hours
        if hours <= 0:
            return True
        profile = self._repo.get_or_create_profile(
            user_id,
            default_persona_id=self._config.default_persona_id,
            default_timezone=self._config.timezone,
        )
        last_iso = self._repo.get_last_user_activity_utc(
            user_id, timezone_name=profile.get("timezone") or self._config.timezone
        )
        if not last_iso:
            return False
        last_dt = time_utils.parse_iso_utc(last_iso)
        ref_now = now_utc or time_utils.now_utc()
        elapsed_sec = (ref_now - last_dt).total_seconds()
        return 0.0 <= elapsed_sec <= hours * 3600.0

    def remaining_daily_budget(self, now_date: Optional[str] = None) -> int:
        limit = self._config.bg_llm_daily_limit
        if limit <= 0:
            return 0
        date_str = now_date or time_utils.local_date_str(self._config.timezone)
        used = self._repo.count_daily_background_llm_calls(date_str)
        return max(0, limit - used)

    def can_run_background_llm(
        self,
        user_id: str,
        *,
        require_active: bool = False,
        now_date: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> tuple[bool, str]:
        if not self.is_user_allowed(user_id):
            return False, "user_not_allowed"
        if require_active and not self.is_user_recently_active(user_id, now_utc=now_utc):
            return False, "user_inactive"
        if self.remaining_daily_budget(now_date=now_date) <= 0:
            return False, "daily_bg_limit_reached"
        return True, "ok"

    def status_snapshot(self, now_date: Optional[str] = None) -> dict[str, Any]:
        date_str = now_date or time_utils.local_date_str(self._config.timezone)
        limit = self._config.bg_llm_daily_limit
        used = self._repo.count_daily_background_llm_calls(date_str)
        return {
            "date": date_str,
            "daily_limit": limit,
            "used_today": used,
            "remaining": max(0, limit - used) if limit > 0 else 0,
            "tripped": used >= limit if limit > 0 else True,
            "allowed_users": list(self._config.bg_allowed_users),
            "active_window_hours": self._config.bg_active_window_hours,
        }
