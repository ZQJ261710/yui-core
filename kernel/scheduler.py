"""Per-user isolated background scheduler for reminders, proactive ticks, and cyber autonomy."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable, Optional

from kernel import time_utils
from kernel.bus import EventBus
from kernel.config import KernelConfig
from kernel.services.budget import BackgroundBudgetGuard
from kernel.services.desktop_perception import DesktopPerceptionService
from kernel.services.emotion import EmotionService
from kernel.services.inner_mind import InnerMindService
from kernel.services.life import LifeService
from kernel.services.memory import MemoryService
from kernel.services.mutter import MutterAndVoiceService
from kernel.services.proactive import ProactiveService
from kernel.services.reminders import ReminderService
from kernel.services.tasks import BackgroundTaskManager
from kernel.storage.repositories import KernelRepository

_LOGGER = logging.getLogger(__name__)


class KernelScheduler:
    """Coordinate background periodic loops with per-user reentrancy locks and fault isolation."""

    def __init__(
        self,
        repo: KernelRepository,
        config: KernelConfig,
        bus: EventBus,
        budget: BackgroundBudgetGuard,
        tasks: BackgroundTaskManager,
        *,
        reminders: ReminderService,
        proactive: ProactiveService,
        life: LifeService,
        inner_mind: InnerMindService,
        memory: MemoryService,
        emotion: EmotionService,
        mutter: MutterAndVoiceService,
        desktop: Optional[DesktopPerceptionService] = None,
    ) -> None:
        self._repo = repo
        self._config = config
        self._bus = bus
        self._budget = budget
        self._tasks = tasks
        self._reminders = reminders
        self._proactive = proactive
        self._life = life
        self._inner_mind = inner_mind
        self._memory = memory
        self._emotion = emotion
        self._mutter = mutter
        self._desktop = desktop

        self._user_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._loop_tasks: list[asyncio.Task[Any]] = []
        self._running = False
        self._last_mutter_at: dict[str, datetime] = {}

    def _lock_for(self, job: str, user_id: str) -> asyncio.Lock:
        return self._user_locks.setdefault((job, user_id), asyncio.Lock())

    def _candidate_bg_users(self) -> list[str]:
        users: list[str] = []
        seen: set[str] = set()
        for uid in self._config.bg_allowed_users:
            clean = (uid or "").strip()
            if clean and clean != "*" and clean not in seen:
                seen.add(clean)
                users.append(clean)
        for profile in self._repo.list_profiles():
            uid = str(profile.get("user_id") or "").strip()
            if uid and uid not in seen and self._budget.is_user_allowed(uid):
                seen.add(uid)
                users.append(uid)
        return users

    async def _run_isolated_user_job(
        self,
        job_name: str,
        user_id: str,
        coro_factory: Callable[[], Awaitable[Any]],
    ) -> tuple[str, Any]:
        lock = self._lock_for(job_name, user_id)
        if lock.locked():
            return "skipped_reentrant", None
        async with lock:
            try:
                res = await coro_factory()
                return "ok", res
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _LOGGER.exception(
                    "Scheduler job '%s' failed for user '%s': %s",
                    job_name,
                    user_id,
                    exc,
                )
                return "error", str(exc)

    async def tick_reminders(
        self, *, now_local_by_user: Optional[dict[str, datetime]] = None
    ) -> dict[str, Any]:
        """Fire all due reminders per user; isolates errors per user and never skips on LLM budget."""
        user_ids = self._repo.list_users_with_pending_reminders()
        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        skipped: list[str] = []

        for uid in user_ids:
            now_override = (now_local_by_user or {}).get(uid)
            status, val = await self._run_isolated_user_job(
                "reminders",
                uid,
                lambda u=uid, dt=now_override: self._reminders.fire_due_reminders_for_user(
                    u, now_local=dt
                ),
            )
            if status == "ok":
                results[uid] = val
            elif status == "skipped_reentrant":
                skipped.append(uid)
            else:
                errors[uid] = str(val)

        return {"checked_users": user_ids, "fired": results, "skipped": skipped, "errors": errors}

    async def tick_proactive(self, *, force: bool = False) -> dict[str, Any]:
        """Run one proactive evaluation pass across allowed active users."""
        candidates = self._candidate_bg_users()
        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        skipped: list[str] = []

        for uid in candidates:
            status, val = await self._run_isolated_user_job(
                "proactive",
                uid,
                lambda u=uid: self._proactive.tick_user(u, reason="periodic", force=force),
            )
            if status == "ok":
                results[uid] = val
            elif status == "skipped_reentrant":
                skipped.append(uid)
            else:
                errors[uid] = str(val)

        return {"checked_users": candidates, "results": results, "skipped": skipped, "errors": errors}

    async def tick_autonomy(self, *, force: bool = False) -> dict[str, Any]:
        """Run background life evolution, cyber curiosity/reflection, maintenance, and sleep mutters."""
        self._repo.expire_stale_approvals(ttl_minutes=15)
        candidates = self._candidate_bg_users()
        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        skipped: list[str] = []

        async def _autonomy_for_user(uid: str) -> dict[str, Any]:
            profile = self._repo.get_or_create_profile(
                uid,
                default_persona_id=self._config.default_persona_id,
                default_timezone=self._config.timezone,
            )
            tz_name = str(profile.get("timezone") or self._config.timezone)
            persona_id = str(profile.get("active_persona_id") or self._config.default_persona_id)
            persona = self._repo.ensure_default_persona(persona_id)
            now_utc = time_utils.now_utc()
            now_local = now_utc.astimezone(time_utils.resolve_timezone(tz_name))

            maint_res = self._memory.run_lifecycle_maintenance(
                uid, persona_id=persona_id, now=now_local
            )
            history = self._repo.get_recent_messages(uid, limit=8)
            presence = self._repo.get_presence(uid)
            desktop_summary = (
                self._desktop.format_context_block(uid, now=now_local)
                if self._desktop is not None
                else ""
            )
            await self._life.ensure_up_to_date(
                uid,
                persona,
                force=force,
                recent_chat=history,
                presence=presence,
                desktop_summary=desktop_summary,
                is_background=True,
                now=now_local,
            )
            explore_res = await self._inner_mind.explore_cyber_world(
                uid,
                persona,
                force=force,
                is_background=True,
                now=now_local,
            )
            refl_res = await self._inner_mind.run_daily_reflection(
                uid,
                persona,
                force=force,
                is_background=True,
                now=now_local,
            )

            mutter_text = ""
            if 1 <= now_local.hour < 6 and self._bus.has_online_ws(uid):
                last_mutter = self._last_mutter_at.get(uid)
                if last_mutter is None or (now_utc - last_mutter).total_seconds() >= 2700:
                    emo = self._emotion.get_state(uid, persona_id, tz_name=tz_name, now=now_local)
                    mutter_res = self._mutter.publish_sleep_mutter(
                        uid,
                        persona_name=str(persona.get("name") or "Yui"),
                        emotion_state=emo,
                    )
                    mutter_text = str(mutter_res.get("reply") or "")
                    if mutter_text:
                        self._last_mutter_at[uid] = now_utc

            return {
                "archived_memories": int((maint_res or {}).get("archived_count", 0)),
                "explored": bool(isinstance(explore_res, dict) and explore_res.get("ok")),
                "reflected": bool(isinstance(refl_res, dict) and refl_res.get("ok")),
                "mutter": bool(mutter_text),
            }

        for uid in candidates:
            status, val = await self._run_isolated_user_job(
                "autonomy",
                uid,
                lambda u=uid: _autonomy_for_user(u),
            )
            if status == "ok":
                results[uid] = val
            elif status == "skipped_reentrant":
                skipped.append(uid)
            else:
                errors[uid] = str(val)

        return {"checked_users": candidates, "results": results, "skipped": skipped, "errors": errors}

    async def _loop_runner(
        self, name: str, interval_sec: float, fn: Callable[[], Awaitable[Any]]
    ) -> None:
        while self._running:
            try:
                await fn()
            except asyncio.CancelledError:
                break
            except Exception:
                _LOGGER.exception("Scheduler loop '%s' top-level exception", name)
            try:
                await asyncio.sleep(max(1.0, interval_sec))
            except asyncio.CancelledError:
                break

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._loop_tasks = [
            asyncio.create_task(
                self._loop_runner("reminders", 15.0, self.tick_reminders),
                name="sched:reminders",
            ),
            asyncio.create_task(
                self._loop_runner(
                    "proactive",
                    max(
                        60.0,
                        float(getattr(self._config, "proactive_interval_sec", 300.0) or 300.0),
                    ),
                    self.tick_proactive,
                ),
                name="sched:proactive",
            ),
            asyncio.create_task(
                self._loop_runner("autonomy", 900.0, self.tick_autonomy),
                name="sched:autonomy",
            ),
        ]

    async def stop(self, *, timeout: float = 5.0) -> None:
        self._running = False
        for task in self._loop_tasks:
            if not task.done():
                task.cancel()
        if self._loop_tasks:
            await asyncio.gather(*self._loop_tasks, return_exceptions=True)
        self._loop_tasks.clear()
        await self._tasks.shutdown(timeout=timeout)
